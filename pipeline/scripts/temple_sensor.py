"""Balance tapered strand widths against trained front-camera samples with a sparse coverage Jacobian."""
import numpy as np
import cv2 as cv
from scipy.sparse import coo_matrix
from scipy.optimize import minimize
from . import hair_angles as h,temporal_rays as guide
from .common import ROOT,CP,OUT,read,digest,write
from .journal import signature
from .regions import smooth

OPT=read(ROOT/'configs/temple-sensor.json')
PAGE=h.PAGE/'sensor'


def contributions(pixels,width,shape,steps):
    """Deposit the integrated projected width of a polyline at pixel centres; columns are curves."""
    if (pixels.ndim!=3 or pixels.shape[-1]!=2 or pixels.shape[:2]!=width.shape or width.shape[1]<2
        or width.min()<=0 or len(shape)!=2 or min(shape)<2 or not np.isfinite(pixels).all()
        or not np.isfinite(width).all() or steps<1):
        raise ValueError('Expected finite, positive widths and projected strands')
    height,cols=shape
    v=pixels[:,1:]-pixels[:,:-1]
    span=np.linalg.norm(v,axis=2)
    dw=width[:,1:]-width[:,:-1]
    who=np.broadcast_to(np.arange(len(width))[:,None],span.shape)
    parts=[]
    for t in (np.arange(steps)+.5)/steps:
        q=pixels[:,:-1]+v*t
        area=span*(width[:,:-1]+dw*t)/steps
        x,y=np.moveaxis(q,2,0)
        for i in range(2):
            for j in range(2):
                u=np.floor(x).astype('i')+j
                b=np.floor(y).astype('i')+i
                f=(1.-np.abs(x-u))*(1.-np.abs(y-b))
                ok=(u>=0)&(b>=0)&(u<cols)&(b<height)&(f>0.)
                parts.append((area[ok]*f[ok],b[ok]*cols+u[ok],who[ok]))
    mass,r,c=[np.concatenate(v) for v in zip(*parts)]
    return coo_matrix((mass,(r,c)),shape=(cols*height,len(width))).tocsr()


def balance(field,section,base,prior,span,charge):
    obs=section['photo']
    weight=section['w']*(~section['test'])
    if (weight.sum()<30 or field.shape!=(obs.size,len(prior)) or obs.shape!=base.shape
          or span.shape!=prior.shape or span.min()<0. or weight.min()<0. or charge<=0
          or not np.isfinite(prior).all() or not np.isfinite(base).all() or not np.isfinite(obs).all()):
        raise ValueError('Missing sensor samples or curve prior')
    shape=obs.shape
    diff=base-obs
    bounds=list(zip(prior-span,prior+span))
    blur=lambda x:cv.GaussianBlur(x.reshape(shape),(0,0),OPT['blur'],borderType=cv.BORDER_CONSTANT)
    def residual(x):
        # The Jacobian models a dark strand over brighter skin, so a positive
        # diameter correction reduces the reflected luminance.
        d=blur(field@x)-diff
        robust=np.sqrt(1.+(d/.064)**2)
        g=d*weight/robust
        loss=np.sum(weight*(robust-1.))*(.064**2)+.5*charge*np.sum((x-prior)**2)
        gradient=field.T@blur(g).ravel()+charge*(x-prior)
        return loss,gradient
    sol=minimize(residual,prior,jac=True,method='L-BFGS-B',bounds=bounds,
                 options={'maxiter':OPT['steps'],'ftol':1e-11,'gtol':1.e-8})
    if not np.isfinite(sol.x).all() or np.max(np.abs(sol.x-prior)-span)>1.e-6:
        raise ValueError('Unbounded shaft gain')
    return sol.x


def clip_taper(rad,gain):
    if (rad.shape!=gain.shape or rad.ndim!=2 or np.min(gain)<=0 or np.min(rad)<=0
        or not np.isfinite(gain).all() or not np.isfinite(rad).all()):
        raise ValueError('Invalid taper')
    upper=guide.f.OPT['width_mm'][1]
    return np.minimum.accumulate(np.minimum(upper,rad*gain),axis=1).astype('f')


def registration(modes):
    rows=[['original',0.,0.,0.,0.,0.],*modes.values()]
    return dict(labels=['original',*modes],options=dict(options=rows))


def survey():
    from .transport import LUMA
    from .camera import Camera
    cv.setNumThreads(1)
    source,rec=guide.chart()
    plan,section=h.plans(source,rec,'trial')
    before=read(h.PAGE/'trial.json')
    if plan!=before['specification']:
        raise ValueError('Updated crop or guide')
    cameras=plan['cameras']
    def patch(name):
        row=before['measures'][name]
        plate=ROOT/row['images']/'reference.png'
        if digest(plate)!=row['frames']['reference']:
            raise ValueError('Different front exposure')
        x,y=cameras['reference']['box'][:2]
        a,b,c,d=section['box']
        return cv.imread(str(plate),-1)[b-y:d-y,a-x:c-x,::-1].astype('f')@LUMA/65535.
    camera=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    with np.load(source/'motion.npz') as pack:
        ids,d,w=[pack[k] for k in ('ids','d','w')]
        p,r=pack['points'],pack['radii']
    doc=dict(source=rec['source'],initial=rec['initial'],scene=rec['scene'],sensor=digest(h.PAGE/'trial.json'),
        configuration=OPT,**registration(OPT['modes']),worker=digest(__file__),previous=digest(source/'motion.json'))
    lab=source/'sensor'/signature(None,doc,[])[:12]
    path=lab/'motion.npz'
    register=lab/'motion.json'
    if register.is_file():
        existing=read(register)
        if digest(path)!=existing['digest'] or any(existing[k]!=v for k,v in doc.items()):
            raise ValueError('Changed sensor fit')
        return lab,existing
    lab.mkdir(exist_ok=True,parents=True)
    root=p[0,:,0]
    delta=d.astype(float)
    center,scale=OPT['origin']
    active=w*np.exp(-.5*((root[:,1]-center)/scale)**2)
    front=active*np.exp(-.5*((delta+2.4)/5.7)**2)
    rear=active*np.exp(-.5*((delta+11.25)/4.75)**2)
    front*=.55+.45*smooth((r[0,:,0]-.021)/.022)
    current=patch('open')
    earlier={'original':patch('original')}
    book={}
    matrices={}
    saved_p=[p[0]]
    saved_r=[r[0]]
    for key,(basis,thin,full,taper,bound,ridge) in OPT['modes'].items():
        index=h.which({},basis)
        pts,rad=p[index],r[index]
        if basis not in matrices:
            width=2.*rad*camera.f/camera.depth(pts)
            xy=camera.project(pts)-section['box'][:2]
            base=patch(basis)
            earlier[basis]=base
            jac=contributions(xy,width,base.shape,OPT['subsamples'])
            # Limit corrections where the overlapping hairs already hide the skin.
            transmission=np.clip((base-.036)/np.maximum(.082,current-.036),.12,1.)
            local=np.clip(current-.045,.1,.87)*np.sqrt(transmission)*OPT['opacity_linear']
            matrices[basis]=jac.multiply(local.reshape(-1,1)).tocsr()
        start=-thin*front+full*rear
        scale_profile=1.-taper*front[:,None]*(np.linspace(0.,1.,rad.shape[1])-.37)
        extent=bound*np.minimum(1.,front+rear)
        mix=balance(matrices[basis],section,earlier[basis],start,extent,ridge)
        gain=np.clip((1.+mix[:,None])*scale_profile-1.,*OPT['clip_delta'])+1.
        modified=clip_taper(rad,gain)
        gain=modified/rad
        if modified.min()<=0 or not np.isfinite(modified).all() or np.any(np.diff(modified,axis=1)>.000002):
            raise ValueError('Unexpected negative or flaring tip')
        book[key]=dict(active=int((abs(modified[:,0]-rad[:,0])>.00025).sum()),
          minimum=float(gain.min()),maximum=float(gain.max()),
          correction=float(np.linalg.norm(mix-start)),area_ratio=float(modified.sum()/rad.sum()),
          prior=basis,front_ratio=float(np.average(gain.mean(1),weights=front)),
          behind_ratio=float(np.average(gain.mean(1),weights=rear)))
        a,b=OPT['density_ratio']
        if not a<=book[key]['area_ratio']<=b:
            raise ValueError('Changed total coverage')
        print(key,[(k,round(v,4)) for k,v in book[key].items() if k.endswith('_ratio')],flush=True)
        saved_p.append(pts)
        saved_r.append(modified)
    for arr in saved_p:
        if not np.array_equal(arr[:,0],root):
            raise ValueError('Moved attachment')
    np.savez(path,points=np.stack(saved_p),radii=np.stack(saved_r),ids=ids,d=d,w=w)
    write(register,dict(**doc,file=str(path.relative_to(CP)),digest=digest(path),analysis=book))
    write(PAGE/'chart.json',read(register))
    return lab,read(register)


def cost(result):
    v=result['contrast']
    x=np.array(v['centres'])
    y=np.array(v['profile'])
    part=(x>=-12.)&(x<0.)
    if x.shape!=y.shape or part.sum()!=4 or not np.isfinite(y).all():
        raise ValueError('Expected four 3mm bands near the hairline')
    curve=y[part]
    difference=max(0.,curve[2:].mean()-curve[:2].mean())
    return float(.35*result['reverse']+.50*difference+.15*np.maximum(0.,np.diff(curve)).sum())


def evaluate(label,base,control,new):
    raw=base['metrics']
    ref=control['metrics']
    trial=new['metrics']
    if new['asset']['curves']['anchors']!=base['asset']['curves']['anchors']:
        raise ValueError('Hair roots changed in '+label)
    change={a:cost(trial[a])/max(.01,cost(ref[a])) for a in h.ANGLES}
    value=.73*np.mean(list(change.values()))+.27*max(change.values())
    return dict(ratio=change,cost=float(value),preserved=h.admit(raw,trial),
         approved=bool(h.admit(raw,trial) and value<=OPT['goal'] and max(change.values())<=1.))


def run(stage,keys):
    from .pixel_audit import file
    directory,doc=survey()
    plan,part=h.plans(directory,doc,stage)
    reference=read(h.PAGE/(stage+'.json'))
    source=reference['measures']['original']
    comb=reference['measures']['spread']
    def verify(r):
        if digest(ROOT/r['model'])!=r['asset']['sha']:
            raise ValueError('Changed proof model')
        for k,sha in r['frames'].items():
            path=ROOT/r['images']/(k+'.png')
            if digest(path)!=sha or not file(path)['ok']:
                raise ValueError('Rejected image '+str(path))
    verify(source)
    verify(comb)
    if (plan['cameras']!=reference['specification']['cameras']
         or plan['take']!=reference['specification']['take']):
        raise ValueError('Different photographic conditions')
    trials={}
    for k in keys:
        x=h.shot(directory,plan,part,k,stage)
        verify(x)
        verdict=evaluate(k,source,comb,x)
        print('Width comparison',k,verdict,flush=True)
        trials[k]=dict(value=verdict,exposure=x)
        write(ROOT/x['images']/'widths.json',dict(start=source['frames'],prior=comb['frames'],change=verdict))
    order=sorted([k for k,v in trials.items() if v['value']['approved']],key=lambda k:trials[k]['value']['cost'])
    result=dict(input=digest(h.PAGE/(stage+'.json')),specification=plan,results=trials,choices=order)
    write(PAGE/(stage+'.json'),result)
    return result


def trials():
    return run('trial',list(OPT['modes']))


def crosscheck():
    if not (h.PAGE/'verdict.json').exists():
        raise ValueError('Incomplete re-exposures')
    pilot=trials()
    second=run('repeat',pilot['choices'][:OPT['max_accept']])
    chosen=None
    if second['choices']:
        def score(k):
            return sum(w*row['results'][k]['value']['cost'] for w,row in zip([.31,.69],[pilot,second]))
        chosen=min(second['choices'],key=score)
    record=dict(reference=digest(h.PAGE/'verdict.json'),trial=digest(PAGE/'trial.json'),
                held=digest(PAGE/'repeat.json'),winner=chosen)
    write(PAGE/'verdict.json',record)
    print('Width verdict',chosen,flush=True)
    return record
