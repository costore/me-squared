"""Fit sparse narrow reflectors through the refracting lens and corneal boundaries."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from .common import CP,ROOT,digest,read,write
from .feedback import WORK,load_rgb
from .glints import patches,summary
from .runtime import blender
from .regions import blur,linear

OPT=read(ROOT/'configs/slats.json')


def propose(directions,signal,opt):
    """Non-negative matching pursuit in angular space. Output only a few physical area lights."""
    d=np.asarray(directions,dtype=float)
    signal=np.asarray(signal,dtype=float)
    if len(d)<opt['min_support'] or signal.max()<=1.e-7:
        return []
    r=opt['radius']
    center=np.array([0.,-.09,.033])
    indices=signal.argsort()[::-1][:288]
    anchors=d[indices]
    horiz=np.cross([0.,0.,1.],anchors)
    horiz/=np.maximum(np.linalg.norm(horiz,axis=1,keepdims=True),1.e-8)
    vertical=np.cross(anchors,horiz)
    u=d@horiz.T*r
    v=d@vertical.T*r
    threshold=(d@anchors.T>.78)
    candidates=[]
    basis=[]
    for roll in opt['roll_deg']:
        a=np.deg2rad(roll)
        x=u*np.cos(a)+v*np.sin(a)
        y=-u*np.sin(a)+v*np.cos(a)
        for w,h in opt['sizes']:
            lobes=np.exp(-(x/(w*.69))**4-(y/(h*.59))**4)*threshold
            valid=(np.sum(lobes>.2,axis=0)>=opt['min_support'])
            if not np.any(valid):
                continue
            basis.append(lobes[:,valid].astype('f'))
            candidates.extend([dict(position=center+r*b,width=w,height=h,roll_deg=roll)
                                for b in anchors[valid]])
    if not basis:
        return []
    matrix=np.hstack(basis)
    remaining=signal.copy()
    out=[]
    norm=np.sqrt(np.sum(matrix**2,axis=0))
    active=np.ones(len(norm))
    for j in range(opt['count']):
        response=(remaining@matrix)/np.maximum(norm,.001)
        k=(response*active).argmax()
        if response[k]*active[k]<.006*np.linalg.norm(signal):
            break
        out.append(candidates[k])
        beam=matrix[:,k]
        amplitude=response[k]/norm[k]
        remaining-=amplitude*beam
        active[(beam@matrix)>.37*(norm*norm[k])]=0.
    return out


def measure(base,basis,reference,holdout,opt):
    """Solve transfer coefficients using only training samples and audit withheld blocks."""
    train=~holdout
    if not train.any() or not holdout.any():
        raise ValueError('Angular calibration requires unseen samples')
    base=np.maximum(0.,np.array(base,float))
    basis=np.maximum(0.,np.array(basis,float))
    goal=np.sqrt(reference+.0016)
    def error(p):
        return np.sqrt(base+basis@p+.0016)-goal
    initial=np.zeros(basis.shape[1])
    def residual(p):
        return np.r_[error(p)[train],opt['regularization']*p]
    result=least_squares(residual,initial+1.e-3,bounds=(0.,opt['upper']),loss='soft_l1',f_scale=.045,
                         ftol=1.e-9,gtol=1.e-9,xtol=1.e-9)
    x=result.x
    def loss(mask):
        return [np.mean(abs(error(k)[mask])) for k in [initial,x]]
    train_err=loss(train)
    test_err=loss(holdout)
    return x,dict(train=train_err,heldout=test_err,train_count=np.count_nonzero(train),
                   unseen_count=np.count_nonzero(holdout),converged=result.success,
                   transferable=test_err[0]-test_err[1]>opt['fit_tolerance'])


def radiance(rgb,camera):
    data=linear(np.maximum(.001,rgb)**camera['gamma'])/(2.**camera['exposure'])
    return cv.cvtColor(data.astype('f'),cv.COLOR_RGB2GRAY)


def directions(parent,view,cfg):
    points=np.load(WORK/'p43_incident/cycles_directions.npy')
    y,x=points[:,2].astype(int),points[:,1].astype(int)
    photo=view['rgb'].astype('f')/255.
    observed=load_rgb(parent/'matched.png',photo.shape[1::-1])
    target=radiance(photo,cfg['camera'])
    control=radiance(observed,cfg['camera'])
    difference=blur(target-control,.96)
    high=target-blur(target,3.3)
    evidence=(difference+.24*blur(high,.88))[y,x]
    # The two eye centres are not coincident. Transport approximate return directions
    # to a common reference point before fitting a finite-distance lamp.
    origins=np.stack([(points[:,0]-.5)*.062,np.full_like(y,-.094,dtype='f'),np.full_like(y,.034,dtype='f')],1)
    unit=points[:,6:9]*OPT['radius']+(origins-[0.,-.09,.033])
    unit/=np.linalg.norm(unit,axis=1,keepdims=True)
    lamps=propose(unit,np.clip(evidence,-.016,.103),OPT)
    for lamp in lamps:
        lamp['energy']=OPT['nominal_radiance']*np.pi*lamp['width']*lamp['height']
    return lamps


def probe(parent,folder,view,cfg):
    path=folder/'transfer'
    path.mkdir(exist_ok=True,parents=True)
    manifest=path/'lamps.json'
    if not manifest.exists():
        write(manifest,dict(lights=directions(parent,view,cfg),parent=digest(parent/'portrait.blend')))
    plan=read(manifest)
    if plan['parent']!=digest(parent/'portrait.blend'):
        raise ValueError('Reference changed since light calibration began')
    if not (path/'complete.json').is_file():
        blender('eyelight-geometry','probe_slats',path,file=parent/'portrait.blend',log=folder/'slats.log')
    return path,plan['lights']


def samples(path,lamps,view,cfg):
    groups=patches(view)
    tag=np.maximum.reduce([g['pupil']|g['iris'] for g in groups.values()])
    idx=np.where(tag)
    y,x=idx
    target=radiance(view['rgb'].astype('f')/255.,cfg['camera'])
    def load(name):
        field=cv.imread(str(path/(name+'.exr')),-1)
        if field is None or not np.isfinite(field).all():
            raise ValueError('Missing corneal transfer')
        gray=cv.cvtColor(field,cv.COLOR_BGR2GRAY)
        if gray.shape!=tag.shape:
            gray=cv.resize(gray,tag.shape[1::-1])
        return blur(gray,1.18)[idx]
    base=load('base')
    obs=blur(target,.9)[idx]
    basis=np.stack([load(str(i)) for i in range(len(lamps))],1)
    holdout=((y//5+3*(x//6))%5)==0
    return measure(base,basis,obs,holdout,OPT)


def proposal(parent,folder,cfg,view):
    """Calibrate narrow physical luminaires at the measured returning ray angles of both eyes. Validate on withheld image blocks and damp sclera cast."""
    settings=cfg['optical_scene']
    path,lamps=probe(parent,folder,view,cfg)
    strengths,record=samples(path,lamps,view,cfg)
    start=len(cfg['eyes']['lights'])
    chosen=[]
    if record['transferable']:
        for row,value in zip(lamps,strengths):
            if value<.038:
                continue
            cfg['eyes']['lights'].append([row['position'],row['width'],row['height'],row['energy']*value,True])
            chosen.append(row['roll_deg'])
    settings['slats']=dict(start=start,rolls=chosen)
    ref=view['rgb'].astype('f')/255.
    groups=patches(view)
    desired=summary(ref,groups)
    previous=summary(load_rgb(parent/'matched.png',ref.shape[1::-1]),groups)
    for side in groups:
        key='Sclera.'+side
        a,b=desired[side]['sclera']['mid'],previous[side]['sclera']['mid']
        # Project only part of the correction into pigmentation. It is also
        # affected by shadow and interreflection which will change on relighting.
        ratio=(a+6.)/(b+6.)
        response=np.clip(ratio,.63,1.21)**OPT['sclera_mix']
        settings['color_gain'][key]=np.asarray(settings['color_gain'][key])*response
    cfg['eyes']['sclera']*=.924
    cfg.update(quality=OPT['samples'],final_finish=True)
    return dict(proposed=lamps,exposure=strengths,selected=chosen,report=record,options=OPT)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    groups=patches(view)
    ref=view['rgb'].astype('f')/255.
    def info(img):
        vals=summary(img,groups)
        return dict(iris_spread=np.mean([np.ptp(p['iris']['range']) for p in vals.values()]),
                    sclera_rgb=[p['sclera']['mid'] for p in vals.values()])
    a,b,c=[info(im) for im in (ref,load_rgb(parent/'matched.png',ref.shape[1::-1]),
                                load_rgb(folder/'matched.png',ref.shape[1::-1]))]
    delta=after['regions']['eyes']['delta_e76']-before['regions']['eyes']['delta_e76']
    e1,e2=[np.mean(abs(np.array(a['sclera_rgb'])-np.array(r['sclera_rgb']))) for r in (b,c)]
    return delta<.73 and e2<e1,dict(source=a,initial=b,current=c,color_delta=delta,sclera_mae=[e1,e2])


def guarded(base,basis,reference,sclera,test,opt):
    """Include illumination spill on the ocular whites, with a common angular solution."""
    w=np.ones(base.shape,dtype=float)
    w[sclera]=opt['spill_weight']
    # Enforce a one-sided budget on the sclera. Its global colour response is
    # fitted separately. Only small highlight peaks may raise the irradiance.
    truth=np.where(sclera,np.minimum(reference,base+.0014),reference)
    return measure(base*w,basis*w[:,None],truth*w,test,opt)


def constrained(parent,folder,cfg,view):
    """Refit slat intensities with the added constraint of ocular white spill. Compensate remaining diffuse tint from paired probes."""
    origin=WORK/'p59_slats'
    path=origin/'transfer'
    info=read(path/'lamps.json')
    source=WORK/read(origin/'changes.json')['parent']
    if digest(source/'portrait.blend')!=info['parent']:
        raise ValueError('Camera or source scene changed after light measurement')
    opts=read(ROOT/'configs/guarded.json')
    groups=patches(view)
    region=np.maximum.reduce([v['sclera']|v['iris']|v['pupil'] for v in groups.values()])
    white=np.maximum.reduce([v['sclera'] for v in groups.values()])[region]
    y,x=np.where(region)
    refs=view['rgb'].astype('f')/255.
    def sample(key):
        d=cv.imread(str(path/(key+'.exr')),-1)
        gray=cv.cvtColor(d,cv.COLOR_BGR2GRAY)
        if gray.shape!=region.shape:
            gray=cv.resize(gray,region.shape[1::-1])
        return blur(gray,1.18)[region]
    base=sample('base')
    target=blur(radiance(refs,cfg['camera']),.94)[region]
    lamps=info['lights']
    basis=np.stack([sample(str(j)) for j in range(len(lamps))],1)
    test=((y//5+3*(x//6))%5)==0
    gains,result=guarded(base,basis,target,white,test,opts)
    initial=read(source/'params.json')
    cfg.update(eyes=initial['eyes'],optical_scene=initial['optical_scene'])
    settings=cfg['optical_scene']
    start=len(cfg['eyes']['lights'])
    rolls=[]
    if result['transferable']:
        for row,value in zip(lamps,gains):
            if value<.03:
                continue
            cfg['eyes']['lights'].append([row['position'],row['width'],row['height'],row['energy']*value,True])
            rolls.append(row['roll_deg'])
    settings['slats']=dict(start=start,rolls=rolls)
    a=summary(refs,groups)
    b=summary(load_rgb(source/'matched.png',refs.shape[1::-1]),groups)
    c=summary(load_rgb(origin/'matched.png',refs.shape[1::-1]),groups)
    factor=np.divide(gains.sum(),max(.01,sum(read(origin/'changes.json')['updates']['exposure'])))
    for side in groups:
        label='Sclera.'+side
        goal=a[side]['sclera']['mid']
        before=b[side]['sclera']['mid']
        lit=c[side]['sclera']['mid']
        estimated=before+factor*np.maximum(lit-before,0.)
        adjust=np.clip((goal+7.)/(estimated+7.),.68,1.14)**opts['tint']
        settings['color_gain'][label]=np.asarray(settings['color_gain'][label])*adjust
    cfg.update(quality=opts['samples'],final_finish=True)
    return dict(input=source.name,probes=origin.name,exposure=gains,retained=rolls,
             response=result,spill_ratio=factor,options=opts)
