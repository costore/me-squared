"""Optimize real lamp powers against the original photo, keeping light colours and response fixed."""
from . import radiance_layers as rl
from .common import ROOT,OUT,CP,read,write,digest
from .journal import signature
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import cv2 as cv

OPT=read(ROOT/'configs/calibrated-power.json')
PAGE=rl.PAGE


def objective(base,target,field,weight,charge,robust):
    if (base.ndim!=2 or base.shape!=target.shape or weight.shape!=base.shape
        or base.shape!=field.shape[:2] or field.ndim!=3 or not np.isfinite([base,target,weight]).all()
        or not np.isfinite(field).all() or weight.min()<0. or min(charge,robust,weight.sum())<=0):
        raise ValueError('Invalid sensor samples or power regularization')
    diff=(base-target).astype('d').ravel()
    w=(weight/weight.sum()).astype('d').ravel()
    A=field.astype('d').reshape(len(diff),-1)
    def f(gain):
        delta=diff+A@gain
        tick=np.sqrt(1.+(delta/robust)**2)
        loss=robust**2*np.sum(w*(tick-1.))+.5*charge*np.dot(gain,gain)
        grad=A.T@(w*delta/tick)+charge*gain
        return loss,grad
    return f


def adjust(base,target,field,weight,charge,sigma):
    cost=objective(base,target,field,weight,charge,sigma)
    zero=np.zeros(field.shape[-1])
    start=cost(zero)[0]
    result=minimize(cost,zero,bounds=[(OPT['low']-1.,OPT['high']-1.)]*len(zero),jac=True,method='L-BFGS-B',
               options={'ftol':1.e-14,'gtol':1.e-10,'maxiter':OPT['steps'],'maxcor':22})
    if result.fun>start+1.e-13 or not np.isfinite(result.x).all():
        raise ValueError('Invalid power result')
    return dict(before=float(start),after=float(result.fun),converged=bool(result.success),
            steps=int(result.nit),message=str(result.message),power=(1.+result.x).tolist())


def withdraw(valid,hold,margin,seed,n):
    if margin<=0. or not np.isfinite(hold).all() or hold.shape[-1]!=2 or n<=0:
        raise ValueError('Missing held pixels')
    coords=np.column_stack(np.where(valid))[:,::-1]
    dist=cKDTree(hold).query(coords)[0]
    eligible=coords[dist>margin]
    if len(eligible)<n:
        raise ValueError('Too few camera sites without overlap')
    return eligible[np.random.default_rng(seed).choice(len(eligible),n,replace=False)]


def transfer(frame,xy,scale,sigma):
    height,width=frame.shape[:2]
    size=height/scale[1]
    frame=cv.GaussianBlur(frame,(0,0),sigma*size)
    q=((xy+.5)*[width/scale[0],size]-.5).astype('f')
    return np.concatenate([cv.remap(frame,a[None,:,:],None,cv.INTER_LINEAR)[0]
                     for a in np.array_split(q,1+len(q)//25000)])


def design():
    from .analyze_photos import selected
    from .evaluate import sample_regions
    cv.setNumThreads(3)
    photo=selected()[0]
    masks=sample_regions(photo)
    root,screen,proof=rl.scan.il.design()
    response=read(OUT/'edit.json')['camera_response']['effective']
    target=photo['rgb'].astype('f')/255.
    size=target.shape[1::-1]
    actual=OUT/'renders/reference.png'
    anchor=cv.imread(str(actual),cv.IMREAD_UNCHANGED)
    if (digest(actual)!=read(actual.with_suffix('.json'))['sha256'] or anchor.dtype!=np.uint16
         or photo['row']['sha256']!=digest(ROOT/photo['row']['file'])):
        raise ValueError('Invalid photo or reference')
    base=cv.resize(anchor,size,interpolation=cv.INTER_AREA)[:,:,::-1].astype('f')/65535.
    with np.load(root/'points.npz') as z:
        hold=z['pixels'][~z['fit']]
    sigma=OPT['radius']
    region=masks['head'].astype(bool)&~masks['glasses'].astype(bool)
    xy=withdraw(region,hold,OPT['reserve_px'],OPT['seed'],OPT['count'])
    x,y=xy.T
    head=rl.scene_linear(base,response)
    shot=rl.scene_linear(target,response)
    measured=transfer(head,xy,size,sigma)
    reference=transfer(shot,xy,size,sigma)
    saturated=(np.maximum(target[y,x],base[y,x])>.965).astype(float)
    highlight=base[y,x]>.993
    left,right=[],[]
    reports=[]
    for test in [False,True]:
        folder,doc,record=rl.basis(test)
        def band(k):
            return transfer(rl.il.pixels(folder/(k+'.exr')),xy,size,sigma)
        raw=band('Combined')
        signal=np.stack([band(k) for k in record['variable']],axis=2)
        left.append(signal)
        right.append(raw)
        reports.append(record)
    if reports[0]['variable']!=reports[1]['variable']:
        raise ValueError('Changing lamp selection')
    # Estimate relative response from two detectors. Use the actual high-resolution
    # image for the anchor. Recover sensor headroom from raw light paths where clipped.
    raw=.61*right[0]+.39*right[1]
    field=.61*left[0]+.39*left[1]
    start=np.where(highlight,np.maximum(measured,np.minimum(raw,measured+.11)),measured).astype('d')
    signal=field*np.clip((start+.005)/(raw+.005),.72,1.28)[:,:,None]
    request=dict(settings=OPT,camera=response,headers=[digest(PAGE/(k+'.json')) for k in ('pilot','replay')],
          photo=photo['row']['sha256'],reference=digest(actual),hold=digest(root/'points.npz'),worker=digest(__file__))
    lab=rl.scan.WORK/'adjust'/signature(None,request,[])[:14]
    lab.mkdir(parents=True,exist_ok=True)
    data=lab/'observations.npz'
    if not data.exists():
        np.savez_compressed(data,xy=xy,held=hold,baseline=start,observed=reference,
            signal=signal,primary=left[0],secondary=left[1])
    with np.load(data) as z:
        if not all(np.array_equal(z[k],v) for k,v in zip(['xy','held','baseline','observed','signal'],
              [xy,hold,start,reference,signal])):
            raise ValueError('Changed observations')
    power={}
    for label,(charge,nose,other,eyes,headroom) in OPT['profiles'].items():
        emphasis=.53+1.15*masks['skin'][y,x]+.51*masks['forehead'][y,x]+.8*masks['lips'][y,x]
        emphasis=emphasis+eyes*(masks['periocular'][y,x]+1.45*masks['eyes'][y,x]+.63*masks['brows'][y,x])
        boost=other+(nose-other)*masks['nose'][y,x]
        weight=emphasis[:,None]*(1.+saturated*boost[:,None])*np.array([1.,1.21,.76])
        target_level=reference+headroom*(target[y,x]>.993)
        scale=OPT['floor']+np.maximum(start,target_level)
        trial=adjust(start/scale,target_level/scale,signal/scale[:,:,None],weight,charge,OPT['robust'])
        estimates=[]
        for response_field in left:
            difference=np.einsum('nck,k->nc',response_field,np.asarray(trial['power'])-1.)
            estimates.append(float(np.mean(abs(start+difference-reference))))
        factors=trial['power']
        lamps={doc['sources'][k]:v for k,v in zip(record['variable'],factors)}
        power[label]=dict(result=trial,difference=estimates,lamps=lamps)
        print(label,round(trial['after']/trial['before'],5),[round(v,3) for v in (min(factors),max(factors))],
              trial['converged'],np.round(estimates,6),flush=True)
    summary=dict(root=lab.relative_to(ROOT),request=request,observed=digest(data),parameters=power,
        mean_error=float(np.mean(abs(start-reference))),sites=len(xy),reserve=len(hold),
        minimum_separation=float(cKDTree(hold).query(xy)[0].min()))
    write(lab/'power.json',summary)
    write(PAGE/'power.json',summary)
    return lab,summary
