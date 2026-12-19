"""Calibrate the first visible segment of each eyelash on the displaced eyelid."""
import numpy as np
from .common import CP,ROOT,read,write,digest,CONFIG
from .regions import smooth


def cap(p,r,count=24):
    """Sample the boundary of the proximal cross-section in its tangent frame."""
    tangent=(p[:,1]-p[:,0]).astype(float)
    length=np.linalg.norm(tangent,axis=1,keepdims=True)
    if np.min(length)<1.e-6 or np.min(r)<=0. or count<6:
        raise ValueError('Undefined fibre frame')
    axis=tangent/length
    ortho=np.eye(3)[np.argmin(np.abs(axis),axis=1)]
    x=np.cross(axis,ortho)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    y=np.cross(axis,x)
    phi=np.arange(count)*2.*np.pi/count
    offset=np.cos(phi)[None,:,None]*x[:,None]+np.sin(phi)[None,:,None]*y[:,None]
    return p[:,0,None]+offset*r[:,0,None,None]


def audit(p,r,skin):
    from scipy.interpolate import CubicHermiteSpline
    k=p.shape[1]
    t=np.linspace(0.,k-1,4*k-3)
    spline=CubicHermiteSpline(np.arange(k),p,np.gradient(p,axis=1),axis=1)
    points=spline(t)
    gap=skin.distance(points)[0]
    samples=skin.distance(cap(p,r))[0]
    cover=-np.max(samples,axis=1)
    visible=gap>0.
    change=np.diff(visible,axis=1).sum(1)
    length=np.linalg.norm(np.diff(points,axis=1),axis=2)
    fraction=(length*visible[:,1:]).sum(1)/np.maximum(length.sum(1),1.e-6)
    return dict(curves=len(p),center_exposed=int(visible[:,0].sum()),
        reentry=int((change>1).sum()),submerged=int((~visible[:,-1]).sum()),
        partial_cap=int(np.sum(cover<.0)),risk_margin=int(np.sum(cover<.025)),
        minimum_cover_mm=float(cover.min()),cover_mm=np.percentile(cover,[1,5,25,50,95,99]),
        min_visible_fraction=float(fraction.min()),median_visible_fraction=float(np.median(fraction)),
        root_radius_mm=np.percentile(r[:,0],[2,50,98]))


def grow(p,r,skin,seed,recipe):
    """Bury the proximal disk. Leave the distal portion and existing fan intact."""
    depth,gain,ease,variation,fade=recipe
    rng=np.random.default_rng(seed)
    t=np.linspace(0.,1.,p.shape[1])[None]
    influence=1.-smooth(t/ease)
    factor=np.clip(rng.normal(0.,variation,(len(p),1)),-.23,.23)
    h=r*(1.+(np.clip(gain*(1.+factor),.32,.97)-1.)*influence)
    h*=1.-fade*(1.-smooth(t/.65))*(1.+factor*.6)
    desired=depth*np.clip(rng.normal(1.,.12,len(p)),.81,1.29)
    q=p.astype('d')
    for _ in range(3):
        dist=skin.distance(cap(q,h))[0].max(1)
        gap,n=skin.distance(q[:,0])
        # A section can have a buried centre while still crossing the boundary.
        move=np.minimum(np.maximum(0.,dist+desired),np.maximum(.0,gap+.151))
        if np.max(move)<.001:
            break
        q-=move[:,None,None]*n[:,None,:]*influence[:,:,None]
    return q.astype(p.dtype),h.astype(r.dtype)


OPT=read(ROOT/'configs/lash-origin.json')
STUDY=CP/'34_lash_origin'


def intervals(count):
    stride=count['lash_upper']+count['lash_lower']
    return [slice(i*stride,i*stride+count['lash_upper']) for i in (0,1)]


def candidate(p,r,skin,index,opt=OPT,count=CONFIG['groom']):
    if len(p)!=2*(count['lash_upper']+count['lash_lower']) or r.shape!=p.shape[:2]:
        raise ValueError('Changes to eyelash guide order')
    q,h=p.copy(),r.copy()
    if index:
        for i,span in enumerate(intervals(count)):
            q[span],h[span]=grow(p[span],r[span],skin,opt['seed']+i,opt['rows'][index])
    return q,h


def choose(rows,opt=OPT):
    tested=[r for r in rows if r['index'] and not r['collision'] and
          r['minimum_cover_mm']>opt['minimum_cover_mm'] and not r['partial_cap'] and
          r['min_visible_fraction']>opt['visible_fraction'] and r['train']<rows[0]['train']*opt['guard']
          and not (r['reentry'] or r['submerged'] or r['risk_margin'])]
    return min(tested,key=lambda row:row['train'])['index'] if tested else 0


def upper(view,opt=OPT):
    from .cilia import cap as luminance,region,profile
    from .regions import masks
    from .periocular import bands
    from .feedback import load_rgb
    truth,visible,held,box,scale=region(view,opt)
    l,t,r,b=box
    aperture=masks(view)['eyes'][t:b,l:r]
    x,borders=bands(aperture>.46)
    y=np.arange(b-t)[:,None]
    delta=(y-np.interp(np.arange(r-l),x,borders[0])[None,:])/scale
    on=np.zeros(r-l,'f')
    on[x]=1.
    allow=visible*on[None,:]*smooth((delta+8.)/4.7)*smooth((7.-delta)/3.9)
    if min((allow*held).sum(),(allow*~held).sum())<42.:
        raise ValueError('Insufficient upper eyelid evidence')
    def score(path):
        image=luminance(load_rgb(path,view['rgb'].shape[1::-1])[t:b,l:r])
        return dict(train=profile(truth,image,allow*~held,scale),
                    held=profile(truth,image,allow*held,scale),
                    absolute=np.average(abs(truth-image),weights=allow))
    return score,box


def study(parent,folder,view,opt=OPT):
    from .anchor import Contact
    from .coverage import read_hair
    from .runtime import blender
    score,box=upper(view,opt)
    folder.mkdir(exist_ok=True,parents=True)
    p,r=read_hair(parent,'lashes')
    skin=Contact.surface(CP/read(parent/'params.json')['material']['bake_dir'])
    plan=dict(sha=digest(parent/'portrait.blend'),cfg=opt,box=box,wh=list(view['rgb'].shape[1::-1]))
    path=folder/'study.json'
    if path.exists() and read(path)!=plan:
        raise ValueError('Different root or reference study')
    write(path,plan)
    rows=[]
    upper_ids=np.r_[tuple(intervals(CONFIG['groom']))]
    for i in range(len(opt['rows'])):
        npz=folder/('%02d.npz'%i)
        q,h=candidate(p,r,skin,i,opt)
        if not npz.is_file():
            tmp=npz.with_suffix('.writing.npz')
            np.savez(tmp,p=q,r=h)
            tmp.replace(npz)
        with np.load(npz) as actual:
            if not (np.array_equal(actual['p'],q) and np.array_equal(actual['r'],h)):
                raise ValueError('Inconsistent lash variant')
        rows.append(dict(index=i,**audit(q[upper_ids],h[upper_ids],skin)))
    write(folder/'perimeter.json',rows)
    del skin
    status=folder/'status.json'
    if not status.is_file():
        blender('Proximal shaft','probe_cilia',folder,file=parent/'portrait.blend',log=folder/'probe.log')
    report=read(status)
    if report['input']!=digest(path):
        raise ValueError('Stale eyelid optical study')
    for row,measurement in zip(rows,report['rows'],strict=True):
        shot=folder/('%02d.png'%row['index'])
        if measurement['image']!=digest(shot) or measurement['variant']!=digest(shot.with_suffix('.npz')):
            raise ValueError('Broken lash measurement')
        row.update(**measurement,**score(shot))
    index=choose(rows,opt)
    result=dict(rows=rows,best=index,layout=plan,origin=parent.name,
        check='Full guide centreline, proximal disk, globe, spectacle and tear contact. Held stripes are from the reference photograph.')
    write(folder/'fit.json',result)
    return result


def qualified(original,candidate,control,updated,eye_delta,opt=OPT):
    physical=(candidate['minimum_cover_mm']>opt['minimum_cover_mm'] and not candidate['collision']
            and not candidate['partial_cap'] and not candidate['risk_margin'] and
            (original['partial_cap']>0 or original['risk_margin']>0))
    optical=all(new[k]<old[k]*opt['guard'] for old,new in ((original,candidate),(control,updated))
                for k in ('held','absolute'))
    return bool(physical and optical and eye_delta<opt['eye_delta_tolerance'])


def proposal(parent,folder,cfg,view):
    """Refit the proximal disk of each upper lash under the true sculpt surface, retaining its guide and tip. Test independent upper lid columns and the physical eye and tear-line intersections."""
    from .lash_fit import revise
    selected=read(STUDY/'fit.json')
    index=selected['best']
    source=STUDY/('%02d.npz'%index)
    if not index or digest(source)!=selected['rows'][index]['variant']:
        raise ValueError('No verified upper row variant')
    def adjust(key,p,r):
        if key!='lashes':
            return p,r,None
        with np.load(source) as data:
            q,h=data['p'],data['r']
        if not np.array_equal(q[:,-1],p[:,-1]):
            raise ValueError('Unexpected motion of the calibrated distal guide')
        return q,h,dict(peak_mm=np.linalg.norm(q-p,axis=2).max(),measured=selected['rows'][index])
    changes=revise(parent,folder,cfg,adjust)
    cfg['quality']=OPT['samples']
    return dict(winner=index,geometry=changes,control=selected['rows'][0],
           limits='Conditions at the ends inferred from local skin geometry and the appearance of the eyelid.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    fit=read(STUDY/'fit.json')
    score,_=upper(selected()[0])
    original=score(parent/'matched.png')
    updated=score(folder/'matched.png')
    delta=after['regions']['eyes']['delta_e76']-before['regions']['eyes']['delta_e76']
    return qualified(fit['rows'][0],fit['rows'][fit['best']],original,updated,delta),dict(
        initial=original,revised=updated,eye_colour_change=delta)


def main():
    import sys
    from .feedback import WORK
    from .analyze_photos import selected
    from .surface_pass import search
    current=WORK/read(WORK/'depth_response.json')['best']
    result=study(current,STUDY,selected()[0])
    reason='' if result['best'] else 'No collision-free proximal guide with a stable upper eyelid profile'
    search(sys.modules[__name__],'depth_response','lash_origin','p126_roots',
           'front eye bare_eye face left45',reason)


if __name__=='__main__':
    main()
