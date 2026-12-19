"""Single-view trajectory evidence with registered Cycles controls and held-out patches."""
import numpy as np
import cv2 as cv
from . import brow_tracks,centered_guides,groom_fit
from .common import CP,ROOT,read,write,digest
from .feedback import WORK,load_rgb
from .finesse import GuideFailure
from .regions import blur,smooth

OPT=read(ROOT/'configs/brow-paths.json')


def change(render,src,train,px,share,boost):
    """Desired change in optical depth, preserving an independent set of sensor patches."""
    d=.69*np.tanh(np.log((render+.042)/(src+.042))/.69)
    num=blur(d*train,3.8*px)
    weight=blur(train,3.8*px)
    low=num/np.maximum(.02,weight)
    return np.where(train>0.,share*low+boost*(d-low),0.)


def varied(base,projected,scale,lo,hi,ratio,r,beta):
    # Recover the strand-to-strand variance lost when a previously fitted
    # dark fibre gives up part of its projected stroke to a neighbour.
    gauge=r.max(1)
    spread=np.clip(gauge/np.maximum(.0001,np.median(gauge)),.25,3.)**beta
    return preserve(base,projected,scale*spread,lo,hi,ratio)


def preserve(base,projected,scale,lo,hi,ratio):
    # One multiplier accounts for saturation of overlapping shadows. Hold
    # unevidenced roots at unit radius and respect every per-fibre bound.
    target=ratio*base.sum()
    start,end=.1,3.
    def effective(m):
        return np.where(projected>1.e-8,np.clip(scale*m,lo,hi),1.)
    for _ in range(48):
        x=.5*(start+end)
        if projected@effective(x)>target:
            end=x
        else:
            start=x
    return effective(.5*(start+end))


def guard(before,after):
    for key in ('held','full'):
        a,b=before[key],after[key]
        if (b['loss']>=a['loss'] or b['luma_mae']>=a['luma_mae']*1.007 or
            b['detail']>=a['detail']*1.006 or b['structure']>=a['structure']*1.05 or
            b['low']>=a['low']*1.107):
            return False
    return True


def system(parent,folder,view,key,opt):
    from .hair_density import geometry,footprint
    from .strand_inverse import support
    from .surface_contact import Surface
    from .coverage import read_hair
    from .raster import sample
    from .transport import LUMA
    cv.setNumThreads(4)
    cfg=read(parent/'params.json')
    p,r=read_hair(parent,key)
    pigment=np.load(CP/cfg['optical_scene']['filament'][key]['file'])
    isolation=folder/'isolation'
    isolation.mkdir(exist_ok=True,parents=True)
    bare=centered_guides.record(parent,isolation,key,view,opt)
    shift,align=centered_guides.observe(parent,view,key,bare,isolation/'trace.png')
    write(folder/'alignment.json',align)
    if align['fitted']['check']<.41:
        raise GuideFailure('Uncertain correspondence at individual shaft scale')
    px=view['row']['face_width_px']/710.
    cam,z,_=geometry(parent)
    area=support(view,key)
    h,w=view['rgb'].shape[:2]
    x,y,c,d=read(isolation/'isolation.json')['box']
    x,y,c,d=max(x+7,0),max(y+7,0),min(w,c-7),min(h,d-7)
    box=np.s_[y:d,x:c]
    goal=view['rgb'][box].astype('f')@LUMA/255.
    control=load_rgb(isolation/'trace.png',(w,h))[box]@LUMA
    skin=load_rgb(bare,(w,h))[box]@LUMA
    mask=area[box].copy()
    yy,xx=np.ogrid[:d-y,:c-x]
    hold=((xx//5+3*(yy//4))%7==2)
    train=mask*(~hold)
    skin_surface=Surface.surface(CP/cfg['material']['bake_dir'])
    xy=cam.project(p)
    z0=cam.depth(p)
    dark=smooth((.39-pigment)/.25)
    visibility=smooth((sample(z,xy)-z0+.147)/.226)
    influence=visibility.max(1)*sample(area,xy).max(1)*dark
    idx=np.flatnonzero((influence>.078)&(r.max(1)>.0023))
    if len(idx)<27:
        raise GuideFailure('No directly visible roots')
    n=skin_surface.distance(p[idx,0],k=3)[1]
    choices,cost=brow_tracks.bank(p[idx],n,opt['paths'],opt['length'],opt['angle'],opt['bend_mm'],opt['seed'])
    # Bounded blocks keep the working set small enough for CPU-only runs.
    from scipy import sparse
    matrices=[]
    for part in range(0,len(idx),184):
        ii=np.s_[part:part+184]
        q=choices[ii].reshape(-1,p.shape[1],3)
        coords=cam.project(q)
        depth=cam.depth(q)
        radius=np.repeat(r[idx[ii]],opt['paths'],axis=0)
        alpha=smooth((sample(z,coords)-depth+.147)/.226)*np.repeat(dark[idx[ii]],opt['paths'])[:,None]
        columns=footprint(coords+shift-[x,y],radius*2.*cam.f/depth,alpha,goal.shape,1.)
        matrices.append(columns.tocsc())
    M=sparse.hstack(matrices,format='csc')
    baseline=np.asarray(M[:,::opt['paths']].sum(1)).reshape(goal.shape)
    tau=np.log((skin+.042)/(control+.042))
    gain,transfer=brow_tracks.response(baseline,tau,train,px)
    M.data*=gain
    direct=baseline*gain
    # Equalize visibility in the brow heads and tails. The target photo
    # is absent from all weights, registration and optical calibration.
    wt=mask*np.clip((control+.11)/.52,.5,1.46)
    strength=np.asarray(M[:,::opt['paths']].power(2).T@wt.ravel()).ravel()
    inertia=.18*np.median(strength[strength>1.e-8])+.82*strength
    lower=np.full(len(idx),opt['radius'][0])
    upper=np.clip(opt['cap_mm']/r[idx].max(1),1.,opt['radius'][1])
    anchoring=read(ROOT/'configs/anchor.json')[key]
    write(folder/'transfer.json',dict(shift=shift,fit=transfer,adjustable=len(idx),total=len(p),
              matrix=M.shape,mass=np.percentile(strength,[1,25,50,75,99]),line_samples=M.nnz))
    np.savez_compressed(folder/'fit.npz',weight=mask,held=hold,projected=direct,measured=tau,indices=idx)
    bracket=folder/'bracket'
    bracket.mkdir(exist_ok=True)
    rows=[dict(index=0,safe=True)]
    from .anchor import seat
    mass=np.asarray(M.T@mask.ravel()).reshape(len(idx),-1)
    for i,(penalty,shrink,share,boost,area,beta) in enumerate(opt['experiments'],1):
        delta=change(control,goal,train,px,share,boost)
        ids,gauge,score=brow_tracks.select(M,(direct+delta).ravel(),wt.ravel(),cost*(penalty*inertia[:,None]),
                shrink*inertia,lower,upper,opt['iterations'],opt['seed'])
        gauge=varied(mass[:,0],mass[np.arange(len(ids)),ids],gauge,lower,upper,area,r[idx],beta)
        score['actual_gauge']=np.percentile(gauge,[1,5,50,95,99])
        score['total_mass_ratio']=np.sum(mass[np.arange(len(idx)),ids]*gauge)/mass[:,0].sum()
        revised,radius=p.copy(),r.copy()
        revised[idx]=choices[np.arange(len(idx)),ids]
        radius[idx]=brow_tracks.lifted_width(r[idx],gauge,opt['cap_mm'])
        revised,contact=seat(revised,skin_surface,*anchoring,5)
        drift=np.linalg.norm(revised[:,0]-p[:,0],axis=-1)
        arc=lambda a:np.linalg.norm(np.diff(a,axis=1),axis=-1).sum(1)
        ratio=arc(revised)/arc(p)
        before,after=contact['before'],contact['after']
        safe=(not after['unattached'] and not after['submerged_tips'] and drift.max()<.017 and
              ratio.min()>.73 and ratio.max()<1.33 and np.isfinite(radius).all() and np.min(radius)>0.)
        offset=np.linalg.norm(cam.project(revised)-xy,axis=-1)
        out=bracket/('%02d.npz'%i)
        np.savez_compressed(out,p=revised,r=radius,assignment=ids,gauge=gauge)
        rows.append(dict(index=i,safe=bool(safe),fit=score,contact=contact,
                    drift_mm=drift.max(),arc_ratio=np.percentile(ratio,[0,10,50,90,100]),
                    projections_px=np.percentile(offset,[50,90,99,100]),probes_sha=digest(out)))
        print('Alternative',i,'safe',safe,'modified',score['modified'],'loss ratio',score['final']/score['initial'],
               'peak root shift',drift.max(),flush=True)
    return dict(box=[x,y,c,d],sha=digest(parent/'portrait.blend'),cfg=opt,region=key,
                steps=rows,wh=[w,h],fit=digest(folder/'fit.npz'))


def screen(parent,folder,view,key='brows',opt=OPT):
    from .runtime import blender
    bracket=folder/'bracket'
    spec=bracket/'request.json'
    if not spec.exists():
        write(spec,system(parent,folder,view,key,opt))
    request=read(spec)
    if (request['sha']!=digest(parent/'portrait.blend') or request['cfg']!=opt or
            request['fit']!=digest(folder/'fit.npz') or key!=request['region']):
        raise ValueError('Changed path inputs')
    if not (bracket/'capture.json').is_file():
        blender('tracing-'+key,'probe_tracks',bracket,file=parent/'portrait.blend',log=bracket/'exposures.log')
    data=read(bracket/'capture.json')
    if data['sha']!=digest(spec):
        raise ValueError('Stale fibre bracket')
    metric=groom_fit.evaluate_bracket(folder,view)
    rows=[]
    for step in request['steps']:
        i=step['index']
        image=bracket/('%02d.png'%i)
        if digest(image)!=data['hashes'][i]:
            raise ValueError('Incorrect exposure in trajectory comparison')
        rows.append(dict(index=i,safe=step['safe'],**metric(image)))
    choice=brow_tracks.route(rows)
    result=dict(selected=choice,condition=request['steps'][choice],rows=rows)
    write(folder/'selection.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Fit the trajectory, curvature, length and diameter of each eyebrow fibre to a calibrated optical-depth residual. Use true, geometrically attached shafts and preserve unobserved growth."""
    from .lash_fit import revise
    key='brows'
    result=screen(parent,folder,view,key)
    winner=result['selected']
    path=folder/'bracket'/('%02d.npz'%winner)
    if digest(path)!=result['condition']['probes_sha']:
        raise ValueError('Trajectory study mismatch')
    def replace(k,p,r):
        if k!=key:
            return p,r,{}
        with np.load(path) as measurements:
            return measurements['p'],measurements['r'],result['condition']
    changes=revise(parent,folder,cfg,replace)
    return dict(key=key,settings=OPT,**changes,transfer=read(folder/'transfer.json'))


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    check=consistency(parent,folder,before,after,['brows'])
    test=groom_fit.evaluate_bracket(folder,selected()[0])
    a,b=[test(t/'matched.png') for t in (parent,folder)]
    choice=read(folder/'selection.json')
    chosen=choice['rows'][choice['selected']]
    controls=guard(choice['rows'][0],chosen)
    protect=OPT['protected']
    ok=(controls and guard(a,b) and check['dino'][1]<check['dino'][0]*protect['dino'] and
        check['aligned'][1]>check['aligned'][0]-protect['identity'] and
        check['delta_e'][1,0]<check['delta_e'][0,0]+protect['color'] and
        check['regional'][1,0]<check['regional'][0,0]*protect['brows'])
    return bool(ok),dict(probe=controls,comparisons=[a,b],**check)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    subject=WORK/read(WORK/'mount_pair.json')['best']
    skip='' if 'brows' in read(subject/'params.json').get('optical_scene',{}).get('filament',{}) else 'No registered brows'
    search(sys.modules[__name__],'mount_pair','brow_paths','p134_tracks','front eye bare_face left45',
           reason=skip,errors=(GuideFailure,))
