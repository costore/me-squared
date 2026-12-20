"""Reduce a local reversal in the projected 3D scalp area near the temple.

Each side uses its own hairline. The shape of the hidden side is a haircut
prior. A paired front exposure constrains visible transmission and orientation.
"""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import temporal_crop as tc
WORK=CP/'feedback'
OPT=read(ROOT/'configs/falloff.json')


class Weak(ValueError):
    pass


def projected(p,r):
    """Side-projected shaft area, excluding foreshortening in the profile direction."""
    return np.sum(np.linalg.norm(np.diff(p[:,:,1:],axis=1),axis=2)*(r[:,1:]+r[:,:-1]),axis=1)


def decreasing(values):
    from scipy.optimize import isotonic_regression
    if not np.isfinite(values).all() or np.min(values)<0.:
        raise ValueError('Invalid density')
    return np.stack([isotonic_regression(line,increasing=False).x for line in values])


def flare(v):
    return float(np.sum(np.maximum(0.,np.diff(v,axis=1)))/max(1.e-6,np.sum(v.max(axis=1))))


def shape(p,r,gain,photo,mode,opt=OPT):
    down,up,sweep,weight=mode
    k=gain*np.where(gain<0.,down,up)
    shift=np.maximum(k,0.)*sweep
    q=p.copy()
    stem=p-p[:,:1]
    # Fill backward gaps by following the skull. Limit the added projected
    # width at grazing incidence to avoid a dark vertical silhouette.
    q[:,:,2]+=stem[:,:,2]*np.expm1(.89*shift[:,None])
    q[:,:,0]-=stem[:,:,0]*.39*shift[:,None]
    radius=np.exp(k-.41*shift+photo*weight)
    taper=np.clip(r[:,0]*radius,*opt['width_mm'])/r[:,0]
    taper=np.where(abs(k)+abs(weight*photo)<1.e-8,1.,taper)
    return q,r*taper[:,None]


def preserved(before,after,opt=OPT):
    return all(after[k]<=before[k]*opt['guard'][k] for k in ['fit','held','coverage','orientation','texture'])


def choose(scores,prior,opt=OPT):
    if len(scores)!=len(prior) or not scores:
        raise ValueError('Mismatched temple trials')
    ids=[i for i,v in enumerate(scores) if i and preserved(scores[0],v,opt)
                     and prior[i]<prior[0]*opt['guard']['improve']]
    if not ids:
        raise Weak('No smoother haircut preserved the photographed edge on both subsets')
    # Optimisation uses the fitted pixels and the 3D prior only.
    return min(ids,key=lambda i:scores[i]['fit']/scores[0]['fit']+.037*prior[i]/prior[0])


def domain(p,sign,opt=OPT):
    from .sideburn import hair_edge
    from .regions import smooth
    root=p[:,0]
    x,y,z=root.T
    height=opt['height_mm']
    dist=opt['distance_mm']
    d=z-hair_edge(root,sign)(y)
    lo,hi=height
    near,far=dist
    ids=np.flatnonzero((x*sign>37.)&(lo<=y)&(y<hi)&(near<=d)&(d<far))
    if len(ids)<520:
        raise Weak('No support at the temple')
    v=y[ids]-lo
    u=d[ids]-near
    rise=smooth(np.minimum(v,hi-y[ids])/opt['blend_mm'][0])
    reach=smooth(np.minimum(u,far-d[ids])/opt['blend_mm'][1])
    return dict(ids=ids,shape=[hi-lo,far-near],xy=np.column_stack([u,v]),w=reach*rise,
                sign=sign)


def density(data,p,r,opt=OPT):
    from scipy.ndimage import gaussian_filter
    u,v=data['xy'].astype(int).T
    area=np.zeros(data['shape'])
    np.add.at(area,(v,u),projected(p,r))
    return gaussian_filter(area,opt['sigma_mm'])


def pressure(data,p,r,visible,opt=OPT):
    from .raster import sample
    val=density(data,p,r,opt)
    goal=decreasing(val)
    field=np.clip(np.log((goal+.0045)/(val+.0045)),*opt['log_gain'])
    gain=sample(field.astype('f'),data['xy']-.5)*data['w']
    return gain,np.clip(visible,-.24,.37)*data['w']


def image_prior(src,view,part,p,opt=OPT):
    from .camera import Camera
    from .feedback import load_rgb
    from .transport import LUMA
    from .raster import sample
    from .gloss import mean
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    uv=cam.project(p)-.5-part['box'][:2]
    frame=load_rgb(src/'matched.png',view['rgb'].shape[1::-1])[part['area']]@LUMA
    w=part['w']*(~part['test'])
    value=mean(frame-part['photo'],w,opt['image_px']*part['px'])
    active=np.all((uv>0.)&(uv<np.asarray(w.shape[::-1])-1.),axis=2)
    return np.mean(sample(value*part['w'],uv)*active,axis=1)*4.3


def create(src,lab,view,opt=OPT,edit=shape):
    from .coverage import read_hair
    from .anchor import Contact,stats
    p,r=read_hair(src,'scalp')
    regions=[]
    for part in tc.targets(view):
        data=domain(p,part['sign'],opt)
        ids=data['ids']
        areas=density(data,p[ids],r[ids],opt)
        regions.append((flare(areas),data,part))
    base,data,side=max(regions,key=lambda a:a[0])
    print('Profile reversals',[round(float(v[0]),4) for v in regions],flush=True)
    if base<opt['guard']['minimum']:
        raise Weak('No local density reversal')
    ids=data['ids']
    origin=p[ids]
    radii=r[ids]
    visible=image_prior(src,view,side,origin,opt)
    k,photo=pressure(data,origin,radii,visible,opt)
    scalp=Contact.surface(CP/read(src/'params.json')['material']['bake_dir'])
    pts=[]
    rad=[]
    charts=[]
    records=[]
    for j,mode in enumerate(opt['options']):
        q,t=edit(origin,radii,k,photo,mode,opt)
        end=scalp.distance(q[:,-1])[0]
        moved=np.linalg.norm(q-origin,axis=2).max(1)
        skip=(end<.05)|(moved>opt['max_shift_mm'])
        q[skip]=origin[skip]
        t[skip]=radii[skip]
        status=stats(scalp.distance(q[:,[0,-1]])[0])
        if status['unattached'] or status['submerged_tips'] or not np.array_equal(origin[:,0],q[:,0]):
            raise Weak('Temporal scalp root or tip failed')
        change=np.linalg.norm(q[:,-1]-origin[:,-1],axis=1)
        chart=density(data,q,t,opt)
        rec=dict(reversal=flare(chart),contacts=status,cutoff=int(skip.sum()),peak_mm=change.max(),
                   changed=int((abs(t[:,0]-radii[:,0])>.001).sum()))
        print('Taper',j,round(rec['reversal'],5),rec['changed'],rec['cutoff'],flush=True)
        pts.append(q)
        rad.append(t)
        records.append(rec)
        charts.append(chart)
    path=lab/'motion.npz'
    lab.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,points=np.stack(pts),radii=np.stack(rad),ids=ids,density=np.stack(charts))
    doc=dict(file=path.relative_to(CP).as_posix(),digest=digest(path),initial=len(p),active=len(ids),
             sign=data['sign'],records=records,source=src.name,scene=digest(src/'portrait.blend'),options=opt)
    write(lab/'motion.json',doc)
    return doc


def exposure(src,path,view,doc,modes,samples,seed):
    from .feedback import load_rgb
    from .transport import LUMA
    from .shaft_flow import score
    from .optical_series import series
    from .generate_textures import png
    target=next(v for v in tc.targets(view) if v['sign']==doc['sign'])
    source=series(src,path,view,'shaft_flow',doc,modes,target['box'],seed,samples)
    scores=[]
    images=[view['rgb'][target['area']].astype('f')/255.]
    for i,mode in enumerate(modes):
        z=load_rgb(source/f'{i:03d}.png')[target['area']]
        m=score(target['photo'],z@LUMA,target['w'],target['test'],target['px'])
        scores.append(m)
        print('Temple test',mode,np.round(list(m.values()),6),flush=True)
        images.append(z)
    write(path/'metrics.json',dict(sha=digest(source/'series.json'),modes=modes,scores=scores))
    png(path/'comparison.png',np.hstack(images))
    return scores


def study(src,lab,view,opt=OPT,edit=shape):
    record=lab/'motion.json'
    if not record.is_file():
        create(src,lab,view,opt,edit)
    doc=read(record)
    if (doc['digest']!=digest(CP/doc['file']) or doc['scene']!=digest(src/'portrait.blend')
         or doc['options']!=opt):
        raise ValueError('Different taper study')
    values=[k['reversal'] for k in doc['records']]
    search=exposure(src,lab/'search',view,doc,list(range(len(values))),opt['samples'],opt['seed'])
    try:
        mode=choose(search,values,opt)
    except Weak:
        mode=0
    result=dict(selected=mode,initial=search,scores=values,source=digest(record),verified=False)
    if mode:
        check=exposure(src,lab/'check',view,doc,[0,mode],opt['confirm_samples'],opt['seed']+539)
        result.update(check=check,verified=preserved(*check,opt))
    write(lab/'solution.json',result)
    return result


def proposal(parent,folder,cfg,view,opt=OPT,edit=shape):
    """Reduce the largest side-profile density reversal by redistributing existing shaft area. Fit a separate photometric term with masked frontal samples. Keep roots and evaluate with two Cycles seeds."""
    from .lash_fit import revise
    from .shaft_flow import variant
    if 'hairline' not in view['ann']:
        raise Weak('No observed scalp boundary')
    lab=folder/'shape'/parent.name
    result=study(parent,lab,view,opt,edit)
    if not result['verified']:
        raise Weak('No taper qualified on both exposures')
    doc=read(lab/'motion.json')
    mode=result['selected']
    def adjust(key,p,r):
        if key!='scalp':
            return p,r,None
        with np.load(CP/doc['file']) as data:
            q,t=variant(p,r,data,mode)
            if not np.array_equal(q[:,0],p[:,0]):
                raise ValueError('Shifted temporal hair root')
        return q,t,doc['records'][mode]
    proof=revise(parent,folder,cfg,adjust)
    cfg['native']=dict(shaft_flow=dict(source=doc,mode=mode,expected=cfg['hair_variant']))
    return dict(settings=opt['options'][mode],profile_side=doc['sign'],diagnostics=proof['diagnostics'],
             trials=result,evidence=digest(lab/'solution.json'),limits='The side area variation is a prior. No physical profile is measured from the single portrait.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .feedback import load_rgb
    from .transport import LUMA
    from .shaft_flow import score
    view=selected()[0]
    params=read(folder/'params.json')['native']['shaft_flow']
    doc=params['source']
    part=next(d for d in tc.targets(view) if d['sign']==doc['sign'])
    def metric(src):
        image=load_rgb(src/'matched.png',view['rgb'].shape[1::-1])[part['area']]@LUMA
        return score(part['photo'],image,part['w'],part['test'],part['px'])
    first,last=metric(parent),metric(folder)
    a,b=(doc['records'][k]['reversal'] for k in (0,params['mode']))
    check=consistency(parent,folder,before,after,['hair','forehead','head'])
    g=OPT['guard']
    ok=bool(preserved(first,last) and b<a*g['improve'] and after['loss']<before['loss']*g['max_loss']
          and check['regional'][1,0]<check['regional'][0,0]*g['hair'] and
          check['dino'][1]<check['dino'][0]*g['dino'] and
          check['aligned'][1]>=check['aligned'][0]-g['face'] and
          check['delta_e'][1,0]<check['delta_e'][0,0]+g['delta'])
    return ok,dict(prior=[a,b],before=first,after=last,applied=read(folder/'hairstyle.json'),**check)


def main():
    from .revision import search
    return search('return_wire','falloff','p195_falloff',proposal,criterion,
              'front face left45 right45 left90 right90',errors=(Weak,tc.Weak))


if __name__=='__main__':
    main()
