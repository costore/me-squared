"""Match both exposed ear silhouettes independently to the portrait contour."""
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import lsq_linear
from .common import CP,ROOT,read,write,digest
from .face_model import triangulate
from .feedback import load_rgb
from .regions import smooth
from .raster import sample,rasterize
from .pinna_surface import limit_step

OPT=read(ROOT/'configs/helix.json')


def rays(seed,side,scale,count):
    center=np.asarray(seed)+np.array([-side*20.,15.])*scale
    angle=np.linspace(-77.,76.,count)
    theta=np.deg2rad(angle)
    direction=np.c_[np.cos(theta)*side,np.sin(theta)]
    radius=np.arange(4.,82.,.215)*scale
    xy=center+radius[None,:,None]*direction[:,None,:]
    return dict(center=center,angle=angle,radius=radius,side=side,scale=scale,xy=xy,
                hold=(np.floor((angle+77.)/6.).astype(int)%4)==1)


def edge(signal,radius,threshold):
    """Subpixel last skin-to-background transition along each polar line."""
    signal=np.asarray(signal)
    valid=signal>threshold
    last=signal.shape[1]-1-np.argmax(valid[:,::-1],axis=1)
    i=np.arange(len(signal))
    first=np.minimum(last+1,len(radius)-1)
    left=signal[i,last]
    right=signal[i,first]
    t=np.clip((left-threshold)/np.maximum(left-right,1.e-9),0.,1.)
    distance=radius[last]*(1.-t)+radius[first]*t
    quality=np.clip((left-right)/np.maximum(.00001,radius[first]-radius[last]),.0,1.)
    return distance,quality*(valid.any(axis=1)&(last+1<len(radius)))


def trace(img,record):
    """Estimate relative redness at the helix and neutral background on each side."""
    u=record['scale']
    chroma=cv.GaussianBlur((img[:,:,0]-img[:,:,2]).astype('f'),(0,0),1.12*u)
    signal=sample(chroma,record['xy'])
    background=np.median(signal[:,-115:])
    high=np.median(np.partition(signal,-12,axis=1)[:,-12])
    z=(signal-background)/max(high-background,.075)
    d,gradient=edge(z,record['radius'],.34)
    reliability=(smooth((gradient*u-.015)/.156)*smooth((d/u-7.)/6.)*smooth((62.-d/u)/10.))
    return d,reliability,dict(background_chroma=background,peak_chroma=high)


def profile_score(current,target,weights,hold):
    err=abs(target-current)
    def mean(sel):
        return np.average(err[sel],weights=weights[sel])
    return dict(fit_mae_px=mean(~hold),hold_mae_px=mean(hold),
                overall_mae_px=np.average(err,weights=weights),
                p90_px=np.percentile(err[weights>.15],90))


def field(sites,distance,side):
    """Superior and lateral support along the rim, locked at the temple and skull."""
    x,y,z=sites.T
    radial=smooth((side*x-64.4)/12.65)*smooth((y+13.)/20.)*smooth((47.-y)/10.)
    radial*=smooth((31.-z)/19.)*smooth((29.+z)/15.)*smooth((distance-2.82)/4.19)
    knots=np.array([0.,9.,18.,25.,32.,39.])
    basis=np.exp(-((y[:,None]-knots)/7.9)**2)
    basis*=radial[:,None]/np.maximum(basis.sum(1,keepdims=True),.01)
    right=np.column_stack([basis,np.zeros_like(basis)])
    up=np.column_stack([np.zeros_like(basis),basis])
    return np.stack([right,up],axis=-1)


def displacement(H,parameters,side):
    motion=np.einsum('ijk,j->ik',H,parameters)
    return np.column_stack([side*motion[:,0],motion[:,1],np.zeros(len(H))])


def measured(view,img,side,num=OPT['angles']):
    seed=view['ann']['ear_bounds'][int(side==1)]
    u=view['row']['face_width_px']/710.
    rec=rays(seed,side,u,num)
    expected,a,photo=trace(view['rgb'].astype('f')/255.,rec)
    observed,b,synthetic=trace(img,rec)
    weight=np.minimum(a,b)
    if 'hinges' in view['ann']:
        top=np.max(np.array(view['ann']['hinges'][int(side==1)])[:,1])+11.*u
        near_y=rec['center'][1]+np.maximum(expected,observed)*np.sin(np.deg2rad(rec['angle']))
        weight*=smooth((near_y-top)/(8.*u))
    rec.update(target=expected,observed=observed,weight=weight,photo=photo,synthetic=synthetic)
    return rec


def geometry(cam,v,q,record):
    """Antialiased foreground of the geometry alone, evaluated on the same rays."""
    u=record['scale']
    oversample=3.75/u
    size=int(np.ceil(177.*u*oversample))
    center=np.asarray(record['center'])
    xy=(cam.project(v)-center)*oversample+size*.5
    d,b,_=rasterize(xy,triangulate(q),cam.depth(v),size,size,True)
    coords=(record['xy']-center)*oversample+size*.5
    support=cv.GaussianBlur((b>=0).astype('f'),(0,0),oversample*u*.89)
    distance,quality=edge(sample(support,coords),record['radius'],.469)
    return distance,quality


class NoEdge(ValueError):
    pass


def optimize(v,q,H,cam,record,opt):
    """Measure nonlinear silhouette sensitivities at progressively smaller steps.

    A measured Cycles contour supplies the baseline. Differentials of the
    projected cage estimate contour motion, including changes of surface point.
    """
    side=record['side']
    start=record['observed']
    target=record['target']
    hold=record['hold']
    scale=record['scale']
    weight=record['weight'].copy()
    num=H.shape[1]
    p=np.zeros(num)
    def contour(z):
        return geometry(cam,v+displacement(H,z,side),q,record)
    first,c=contour(p)
    weight*=smooth((c*scale-.018)/.10)*smooth((8.6-abs(first-start)/scale)/4.8)
    train=weight*(~hold)
    if min(train.sum(),weight[hold].sum()*2)<13.:
        raise NoEdge('Insufficient corresponding ear boundaries')
    before=profile_score(start,target,weight,hold)
    tentative=start.copy()
    best=p.copy()
    history=[]
    best_loss=before['fit_mae_px']
    ridge=opt['ridge']*np.eye(num)
    curvature=opt['curvature']*np.delete(np.diff(np.eye(num),axis=0,n=2),
                                        [num//2-2,num//2-1],axis=0)
    reg=np.vstack([ridge,curvature])
    for iteration in range(opt['training_passes']):
        h=opt['finite_mm']*(.79**iteration)
        deriv=[]
        for dp in np.eye(num)*h:
            high,hi=contour(p+dp)
            low,lo=contour(p-dp)
            J=np.clip((high-low)/scale/(2.*h),-14.,14.)
            deriv.append(np.where(np.minimum(hi,lo)>.012,J,0.))
        J=np.stack(deriv,axis=1)
        err=(target-tentative)/scale
        weights=np.sqrt(train/np.sqrt(1.+(err/3.)**2))
        step=opt['step_mm']*(.78**iteration)
        bounds=(np.maximum(-opt['limit_mm']-p,-step),np.minimum(opt['limit_mm']-p,step))
        move=lsq_linear(np.vstack([weights[:,None]*J,reg]),np.r_[err*weights,-reg@p],
                        bounds=bounds,method='bvls',tol=1.e-7)
        p=p+move.x
        new,gate=contour(p)
        tentative=start+(new-first)
        if np.any((gate<.012)&(weight>.3)):
            break
        row=profile_score(tentative,target,weight,hold)
        history.append(dict(parameters=p.copy(),scores=row))
        if row['fit_mae_px']<best_loss:
            best_loss=row['fit_mae_px']
            best=p.copy()
    delta=displacement(H,best,side)
    pred=start+contour(best)[0]-first
    result=dict(history=history,initial=before,predicted=profile_score(pred,target,weight,hold),
                used_rays=np.count_nonzero(weight),coefficients=best)
    return delta,weight,result


def solve(parent,v,rest,q,cam,view,img,folder,options=OPT):
    from .pinna_surface import remap
    cv.setNumThreads(5)
    distance=np.full(len(v),20.)
    if (parent/'optics.npz').is_file():
        with np.load(parent/'optics.npz') as data:
            if 'temples' in data:
                distance=cKDTree(data['temples'].reshape(-1,3)).query(v)[0]
    change=np.zeros_like(v)
    results=[]
    for n,side in enumerate([-1,1]):
        ids,f=remap(v,q,side)
        record=measured(view,img,side,options['angles'])
        H=field(v[ids],distance[ids],side)
        delta,weight,one=optimize(v[ids],f,H,cam,record,options)
        results.append(one)
        change[ids]+=delta
        np.savez(folder/f'outline{n}.npz',weights=weight,target=record['target'],
                 observed=record['observed'],hold=record['hold'],degrees=record['angle'])
    final,report=limit_step(rest,v,q,change)
    movement=np.linalg.norm(final-v,axis=1)
    return final,dict(sides=results,area=report,locked_change_mm=movement[distance<=2.82].max(initial=0.),
                      peak_mm=movement.max())


def proposal(parent,folder,cfg,view):
    """Recover asymmetric outer helix silhouettes from the actual red-to-background transition, excluding the hinges. Reproject at supersampled resolution, solve constrained smooth shape fields and verify on a fresh full Cycles view."""
    from .anchor import proposal as seat
    from .registered_variant import apply
    from .generate_textures import load_level
    from .reconstruct_face import restore
    base,_,q,_=load_level(0,1)
    cam=restore(CP/'03_relief')[0].cameras[0]
    record=folder/'motion.json'
    path=folder/'rim.npy'
    if not record.is_file():
        v=base+np.load(parent/'delta.npy')
        render=load_rgb(parent/'matched.png',view['rgb'].shape[1::-1])
        proposed,summary=solve(parent,v,base,q,cam,view,render,folder)
        np.save(path,proposed)
        write(record,dict(sha=digest(path),origin=digest(parent/'delta.npy'),summary=summary))
    stored=read(record)
    if stored['origin']!=digest(parent/'delta.npy') or stored['sha']!=digest(path):
        raise ValueError('Stale silhouette proposal')
    sculpt=apply(parent,folder,cfg,base,np.load(path))
    info=seat(parent,folder,cfg,view)
    if any(x['after']['unattached'] or x['after']['submerged_tips'] for x in info['diagnostics'].values()):
        raise ValueError('Detached hair on new helix')
    cfg['quality']=OPT['samples']
    return dict(parameters=stored['summary'],sculpt=sculpt,options=OPT,contacts=info['diagnostics'])


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .analyze_photos import selected
    v=selected()[0]
    photo=v['rgb']
    a,b=[load_rgb(p/'matched.png',photo.shape[1::-1]) for p in [parent,folder]]
    guard=OPT['guard']
    rows=[]
    ok=True
    for i,side in enumerate([-1,1]):
        with np.load(folder/f'outline{i}.npz') as data:
            w,prev,ref,hold=[data[k] for k in ('weights','observed','target','hold')]
        draw=rays(v['ann']['ear_bounds'][i],side,v['row']['face_width_px']/710.,len(w))
        current,_,_=trace(b,draw)
        initial=profile_score(prev,ref,w,hold)
        end=profile_score(current,ref,w,hold)
        rows.append(dict(initial=initial,final=end))
        ok&=(end['overall_mae_px']<min(initial['overall_mae_px']*guard['ratio'],guard['mae_px']) and
             end['hold_mae_px']<initial['hold_mae_px']*guard['held'])
    s=consistency(parent,folder,before,after,['skin'])
    ok&=s['aligned'][1]>s['aligned'][0]-guard['aligned'] and s['dino'][1]<s['dino'][0]*guard['patch']
    return bool(ok),dict(edges=rows,**s)


if __name__=='__main__':
    import sys
    from .analyze_photos import selected
    from .surface_pass import search
    reason='' if 'ear_bounds' in selected()[0]['ann'] else 'No reference helix seeds'
    search(sys.modules[__name__],'pinna','helix','p109_rim','front bare_front left45 right45 left90 right90',
           reason,errors=(NoEdge,))
