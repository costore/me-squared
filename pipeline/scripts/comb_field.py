"""Regularize azimuth of the close-cropped temple while retaining the exact scalp attachment."""
from . import temple_sensor as ts,hair_angles as h
from .common import ROOT,OUT,CP,digest,read,write
from .regions import smooth
from .journal import signature
import numpy as np
import cv2 as cv

OPT=read(ROOT/'configs/comb-field.json')
PAGE=h.PAGE/'direction'


def axis(rad,w):
    if (rad.shape!=w.shape or rad.ndim!=1 or not np.isfinite([rad,w]).all()
            or min(w)<0. or w.sum()<=0.):
        raise ValueError('Invalid strand support')
    q=np.average(np.exp(2j*rad),weights=w)
    return float(.5*np.rad2deg(np.angle(q))),float(abs(q))


def turns(projected,radii,d,w):
    if (projected.shape!=(*radii.shape,2) or d.shape!=w.shape or len(d)!=len(projected)
            or not np.isfinite(projected).all() or radii.min()<=0 or w.min()<0.):
        raise ValueError('Different strand sample')
    delta=projected[:,-1]-projected[:,0]
    length=np.linalg.norm(delta,axis=1)
    rad=np.arctan2(delta[:,0],delta[:,1])
    mass=length*radii.mean(1)*w
    angle=[]
    coherence=[]
    packed=[]
    for a,b in zip(OPT['bins'],OPT['bins'][1:]):
        use=(d>=a)&(d<b)
        if np.count_nonzero(use&(mass>.001))<17:
            raise ValueError('Insufficient field')
        u,v=axis(rad[use],mass[use])
        angle.append(u)
        coherence.append(v)
        packed.append(float(mass[use].sum()/(b-a)))
    drift=np.unwrap(angle,period=180.)
    return dict(angle=angle,coherence=coherence,coverage=packed,gap=float(np.abs(np.diff(drift)).max()),
            span=float(np.ptp(drift)),bend=float(np.abs(np.diff(drift,n=2)).sum()))


def deflect(p,target):
    if (p.ndim!=3 or p.shape[1]<2 or p.shape[2]!=3 or target.shape!=p[:,0].shape
            or not np.isfinite(p).all() or not np.isfinite(target).all()):
        raise ValueError('Invalid strand field')
    a=p[:,-1]-p[:,0]
    size=np.linalg.norm(a,axis=1)
    steps=np.linalg.norm(np.diff(p,axis=1),axis=2)
    if size.min()<.01 or steps.min()<.0001:
        raise ValueError('Collapsed guide')
    move=target-a
    lo,hi=h.OPT['fibre_stretch']
    cosine=np.cos(np.deg2rad(h.OPT['turn_degrees']-.02))
    x=np.zeros(len(p))
    y=np.ones(len(p))
    for j in range(15):
        z=(x+y)*.5
        b=a+move*z[:,None]
        span=np.linalg.norm(b,axis=1)
        ok=(lo+.001<span/size)&(span/size<hi-.001)&((a*b).sum(1)>size*span*cosine)
        x=np.where(ok,z,x)
        y=np.where(ok,y,z)
    flow=np.c_[np.zeros(len(p)),np.cumsum(steps,axis=1)]
    t=flow/flow[:,-1:]
    return (p+t[:,:,None]*x[:,None,None]*move[:,None]).astype(p.dtype)


def axis_target(original,dense,d,w,mode):
    rear,front,near_span,back_span,lateral,volume,blend=mode
    origin,spread=OPT['height']
    amp=w*np.exp(-.5*((original[:,0,1]-origin)/spread)**2)
    mask=amp*smooth((d+49.)/15.)*smooth((11.-d)/8.)
    tip=original[:,-1]-original[:,0]
    forward=dense[:,-1]-dense[:,0]
    hi=smooth((d-OPT['transition'][0])/np.ptp(OPT['transition']))
    prior=np.arctan2(-tip[:,2],-tip[:,1])
    # Retain deviations about the local direction, reducing only the systematic rotation.
    j=np.arange(-56.,20.,2.)
    base=np.zeros(len(j))
    for i,x in enumerate(j):
        weight=amp*np.exp(-.5*((d-x)/3.1)**2)
        base[i]=np.angle(np.sum(np.exp(1j*prior)*weight))
    scatter=np.random.default_rng(OPT['phase_seed']).standard_normal(len(d))
    residual=np.clip(prior-np.interp(d,j,np.unwrap(base)),-1.08,1.08)
    heading=np.deg2rad((1.-hi)*rear+hi*front)+.86*residual+.134*scatter
    extent=((1.-hi)*back_span+hi*near_span)*np.linalg.norm(forward[:,1:],axis=1)
    target=np.column_stack((forward[:,0]-lateral*hi,-np.cos(heading)*extent,-np.sin(heading)*extent))
    q=deflect(original,forward+(target-forward)*(mask*blend)[:,None])
    gain=mask*volume*(np.exp(-.5*((d+20.)/9.)**2)-.46*np.exp(-.5*((d+3.)/6.)**2))
    return q,gain,mask


def prepare():
    from .anchor import Contact,stats
    from .camera import Camera
    from .transport import LUMA
    from .close_proof import hair_choice
    label,prior,sha,source,lab=hair_choice()
    if label!='dense' or digest(prior)!=sha or not read(ts.PAGE/'proof.json')['approved']:
        raise ValueError('Expected the registered first-pass width fit')
    variants=['original','dense',*OPT['profiles']]
    stamp=dict(source=source['source'],initial=source['initial'],scene=source['scene'],labels=variants,recipe=OPT,
        options=dict(options=[[],[],*OPT['profiles'].values()]),base=source['digest'],
        work=digest(__file__),sensor=digest(ROOT/'scripts/temple_sensor.py'),
        view=digest(ROOT/'scripts/hair_angles.py'),previous=digest(ts.PAGE/'proof.json'))
    folder=lab/'field'/signature(None,stamp,[])[:12]
    doc=folder/'motion.json'
    if doc.is_file():
        data=read(doc)
        if digest(CP/data['file'])!=data['digest'] or any(data[k]!=v for k,v in stamp.items()):
            raise ValueError('Wrong motion array')
        return folder,data
    trial=read(ts.PAGE/'trial.json')['results'][label]['exposure']
    open_=read(h.PAGE/'trial.json')['measures']['open']
    plan,sec=h.plans(lab,source,'trial')
    camera=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    def patch(record):
        a,b,c,d=sec['box']
        x,y=plan['cameras']['reference']['box'][:2]
        rgb=ROOT/record['images']/'reference.png'
        if digest(rgb)!=record['frames']['reference']:
            raise ValueError('Wrong baseline')
        return cv.imread(str(rgb),-1)[b-y:d-y,a-x:c-x,::-1].astype('f')@LUMA/65535.
    base=patch(trial)
    bald=patch(open_)
    trans=np.clip((base-.036)/np.maximum(.082,bald-.036),.12,1.)
    local=np.clip(bald-.045,.1,.87)*np.sqrt(trans)*ts.OPT['opacity_linear']
    def sensor(pts,r):
        width=2.*r*camera.f/camera.depth(pts)
        xy=camera.project(pts)-sec['box'][:2]
        mat=ts.contributions(xy,width,base.shape,ts.OPT['subsamples'])
        return mat.multiply(local.reshape(-1,1)).tocsr()
    bake=read(CP/'feedback'/stamp['source']/'params.json')['material']['bake_dir']
    surface=Contact.surface(CP/bake)
    with np.load(CP/source['file']) as z:
        ids,d,w=[z[k] for k in ('ids','d','w')]
        ind=[0,h.which(source,label)]
        pts,rad=z['points'][ind],z['radii'][ind]
    matte=sensor(pts[1],rad[1])
    mass=matte@np.ones(len(w))
    sites=pts[0,:,0]
    weight=w*np.exp(-.5*((sites[:,1]-64.)/7.)**2)
    angles={k:read(OUT/'renders'/(k+'.json')) for k in h.ANGLES}
    record={}
    curves=[]
    widths=[]
    for i,k in enumerate(variants):
        if i<2:
            p,r=pts[i],rad[i]
        else:
            p,prior_gain,amount=axis_target(*pts,d,w,OPT['profiles'][k])
            unsafe=(surface.distance(p[:,[0,-1]])[0][:,1]<h.OPT['soft_tissue_mm'])
            unsafe|=np.max(np.linalg.norm(camera.project(p)-camera.project(pts[0]),axis=2),axis=1)>OPT['max_deviation_px']
            p[unsafe]=pts[1,unsafe]
            mat=sensor(p,rad[1])
            # First-order projected coverage correction around the previous 3D groom.
            bias=cv.GaussianBlur((mass-mat@np.ones(len(w))).reshape(base.shape),(0,0),ts.OPT['blur'],
                                    borderType=cv.BORDER_CONSTANT)
            gain=ts.balance(mat,sec,base+bias,prior_gain,.103*amount,OPT['stability'])
            r=ts.clip_taper(rad[0],np.clip(rad[1]/rad[0]*(1.+gain[:,None]),*OPT['width_clip']))
        gaps=surface.distance(p[:,[0,-1]])[0]
        contact=stats(gaps)
        shift=np.linalg.norm(camera.project(p)-camera.project(pts[0]),axis=2)
        area=float(r.sum()/rad[0].sum())
        if (contact['unattached'] or contact['submerged_tips'] or not np.array_equal(p[:,0],sites)
            or shift.max()>OPT['max_deviation_px'] or not .85<area<1.19):
            raise ValueError('Lost reference '+k+' '+str((area,contact,shift.max())))
        result={}
        for name,pose in angles.items():
            xy=h.roots(p.reshape(-1,3),pose,pose['resolution']).reshape(*p.shape[:2],2)
            result[name]=turns(xy,r,d,weight)
        record[k]=dict(views=result,contact=contact,area=area,peak=float(shift.max()),
                   motion_px=np.percentile(shift[:,-1],[25,50,90,99]))
        print(k,round(area,3),[round(result[key]['gap'],2) for key in h.ANGLES],
              'span 90',round(result['right90']['span'],2),flush=True)
        curves.append(p)
        widths.append(r)
    folder.mkdir(exist_ok=True,parents=True)
    package=folder/'motion.npz'
    np.savez(package,points=np.stack(curves),radii=np.stack(widths),w=w,ids=ids,d=d)
    data=dict(stamp,analysis=record,file=str(package.relative_to(CP)),digest=digest(package))
    write(doc,data)
    write(PAGE/'field.json',data)
    return folder,read(doc)
