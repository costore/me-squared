"""Additive decomposition of reflection sources on a pair of refracted eye apertures."""
import numpy as np
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/nested-light.json')
WORK=CP/'feedback'


class Unavailable(ValueError):
    pass


def withdraw(full,no_room,no_fill):
    if (full.shape!=no_room.shape or full.shape!=no_fill.shape or full.ndim!=3 or full.shape[-1]!=3
            or not np.isfinite([full,no_room,no_fill]).all() or full.mean()<=1.e-6):
        raise ValueError('Missing reflected energy')
    pairs=np.stack([full-no_room,full-no_fill],axis=-1)
    fixed=full-pairs.sum(-1)
    if min(np.minimum(pairs,0.).mean(),np.minimum(fixed,0.).mean())<-.006*full.mean():
        raise ValueError('Components are not additive')
    return np.maximum(pairs,0.)


def gains(names,deltas,fraction,opt=OPT):
    values=np.asarray(deltas)
    bounds=np.array(opt['bounds'])[[0,1]+[2]*len(names)]
    if (not names or len(set(names))!=len(names) or values.shape!=(len(names)+2,)
             or not np.isfinite(values).all() or not 0.<=fraction<=1.
             or np.any(values+1.<bounds[:,0]-1.e-6) or np.any(values+1.>bounds[:,1]+1.e-6)):
        raise ValueError('Changed spectrum or unidentified light')
    scale=values*fraction+1.
    return dict(environment=float(scale[0]),fill=float(scale[1]),params=[0,0.,0.,0.],
                power={k:[float(v)]*3 for k,v in zip(names,scale[2:],strict=True)})


def isolate(src,lab,run):
    from .runtime import blender
    from .production_batches import on
    from .incident_layers import pixels,accounting
    common=read(lab/'linear/spec.json')
    model=src/'portrait.blend'
    if common['source']!=digest(model) or common['motion'] or common['samples']<OPT['calibration']:
        raise ValueError('Stale calibration')
    path=lab/'linear'
    control=read(path/'groups.json')
    record={}
    def verify(folder):
        proof=read(folder/'groups.json')
        if (any(proof[k]!=control[k] for k in ('device','gamma','exposure','lens','matrix','view','placement'))
                or proof['spec']!=digest(folder/'spec.json')
                or list(proof['channels'])!=['Combined',*common['sources']]
                or any(digest(folder/(k+'.exr'))!=v for k,v in proof['channels'].items())):
            raise ValueError('Mismatched source withdrawal')
        record[folder.name]=digest(folder/'groups.json')
        return pixels(folder/'Room.exr')
    original=verify(path)
    full=pixels(path/'Combined.exr')
    quality=accounting(full,[pixels(path/(k+'.exr')) for k in common['sources']])
    plates=[]
    for key in ('environment','fill'):
        dst=lab/key
        spec=dict(common,exclude=key,script=digest(ROOT/'scripts/probe_nested_light.py'))
        if run and not (dst/'spec.json').exists():
            write(dst/'spec.json',spec)
        if read(dst/'spec.json')!=spec:
            raise ValueError('Mismatched withdrawal request')
        if run and not (dst/'groups.json').is_file():
            with on(control['device']):
                blender('Light withdrawal '+key,'probe_nested_light','measure',dst,file=model,log=dst/'cycles.log')
        plates.append(verify(dst))
        setup=read(dst/'setup.json')
        if any(not np.allclose(v,np.asarray(setup['raw'][i])*float(i!=len(plates)-1))
               for i,v in enumerate(setup['applied'])):
            raise ValueError('Expected one removed source')
    return withdraw(original,*plates),dict(measurements=record,relative_mae=float(quality['relative_mae']))


def regions(ids,circles):
    if len(circles)!=2 or ids.ndim!=3 or ids.shape[2]!=3:
        raise Unavailable('Need two registered iris circles and a Cycles identification pass')
    red,green,blue=ids.transpose(2,0,1)
    y,x=np.indices(red.shape)
    parts=[]
    for xx,yy,r in circles:
        dx,dy=(x-xx)/r,(y-yy)/r
        zone=(np.abs(dx)<2.86)&(np.abs(dy)<1.16)
        interior=zone&(np.abs(dy)<1.10)&(np.abs(dx)<2.54)
        pupil=(blue>.56)&interior
        iris=(green>.57)&(red<.32)&interior&~pupil
        white=(red>.57)&(green<.31)&interior&~pupil
        surround=zone&~(pupil|iris|white)
        if min(a.sum() for a in (pupil,iris,white,surround))<max(.08*r*r,30):
            raise Unavailable('Insufficient refracted pupil, iris or sclera')
        parts.append(dict(pupil=pupil,iris=iris,white=white,surround=surround))
    return parts


def partitions(shape,px,opt=OPT):
    x=np.indices(shape)[1]
    block=max(4,int(round(opt['block_px']*px)))
    columns=x//block
    return (columns%3<2)&(x%block<block-1)&(x%block>0),columns%3==2


def eligible(base,row,opt=OPT):
    if any(len(item[part])!=2 for item in (base,row) for part in ('fit','held')):
        raise ValueError('Both eyes must pass both subsets')
    return all(before[key]>0 and after[key]<before[key]*limit
               for group in ('fit','held')
               for before,after in zip(base[group],row[group],strict=True)
               for key,limit in opt['guard'].items())


def weights(parts,columns,opt=OPT):
    value=np.zeros(columns.shape)
    for entry in parts:
        for label,w in opt['weight'].items():
            zone=entry[label]&columns
            if zone.sum()<16:
                raise Unavailable('Not enough transmitted light samples in '+label)
            value[zone]+=w/zone.sum()
    return value


def perceptual(rgb):
    """CIELAB D65, scaled by 1/100. Return a per-observation derivative in display space."""
    a=(rgb+.055)/1.055
    power=rgb>.04045
    linear=np.where(power,a**2.4,rgb/12.92)
    slope=np.where(power,2.4/1.055*a**1.4,1./12.92)
    xyz=np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.072175],
                  [.0193339,.119192,.9503041]])/np.array([.95047,1.,1.08883])[:,None]
    m=np.array([[0.,1.16,0.],[5.,-5.,0.],[0.,2.,-2.]])
    white=linear@xyz.T
    high=white>(6./29.)**3
    cube=np.cbrt(white)
    k=1./(3.*(6./29.)**2)
    f=np.where(high,cube,k*white+4./29.)
    g=np.where(high,1./np.maximum(3.*cube**2,1.e-12),k)
    return f@m.T-[.16,0.,0.],(m@(g[...,None]*xyz))*slope[:,None,:]


def invert(goal,base,fields,weight,gamma,exposure,prior,opt=OPT,space='display'):
    from scipy.optimize import minimize
    from .irradiance import display,pseudo_huber
    mask=weight>0
    if (weight.min()<0. or mask.sum()<64 or fields.shape[:-1]!=base.shape or base.shape!=goal.shape or
           fields.shape[-1]<3 or not np.isfinite(weight).all() or prior<=0. or gamma<=0.):
        raise ValueError('Invalid source or mask array')
    n=fields.shape[-1]
    w=(weight[mask]/weight[mask].sum())[:,None]
    truth=goal[mask].astype('d')
    original=base[mask].astype('d')
    columns=fields[mask].astype('d').reshape(-1,n)
    def residual(x):
        sensor=original+(columns@x).reshape(-1,3)
        prediction,jac=display(sensor,gamma,exposure)
        if space=='cie':
            lab,local=perceptual(prediction)
            loss,rows=pseudo_huber(lab-truth,w,opt['loss_scale'])
            grad=np.einsum('nk,nkc->nc',rows,local)
        else:
            loss,grad=pseudo_huber(prediction-truth,w,opt['loss_scale'])
        return loss+prior*(x@x),columns.T@(grad*jac).ravel()+2.*prior*x
    if space not in ('cie','display'):
        raise ValueError('Unsupported radiometric objective')
    if space=='cie':
        truth=perceptual(truth)[0]
    start=np.zeros(n)
    bounds=np.asarray(opt['bounds'])[[0,1]+[2]*(n-2)]-1.
    r=minimize(residual,start,jac=True,method='L-BFGS-B',bounds=bounds,
               options=dict(maxiter=opt['max_iter'],gtol=1.e-11,ftol=1.e-14,maxls=35))
    seed=float(residual(start)[0])
    if not np.isfinite(r.fun) or not np.isfinite(r.x).all() or r.fun>seed:
        raise Unavailable('Unstable inverse light solve')
    return r.x,dict(space=space,start=seed,loss=float(r.fun),steps=int(r.nit),reason=str(r.message))


def context(lab,view):
    from .feedback import load_rgb
    spec=read(lab/'linear/spec.json')
    a,b,c,d=spec['box']
    image=load_rgb(lab/'parts.png')
    if image.shape!=view['rgb'].shape:
        raise ValueError('Changed visibility resolution')
    visible=regions(image[b:d,a:c],[(x-a,y-b,r) for x,y,r in view['ann']['iris']])
    goal=view['rgb'][b:d,a:c].astype('f')/255.
    fit,held=partitions(goal.shape[:2],view['row']['face_width_px']/710.)
    weights(visible,held)
    return goal,visible,dict(fit=fit,held=held)


def score(ctx,image,opt=OPT):
    import cv2 as cv
    from .transport import LUMA
    goal,parts,columns=ctx
    if image.shape!=goal.shape or not np.isfinite(image).all():
        raise ValueError('Invalid eye proof')
    lab=lambda x:cv.cvtColor(np.clip(x,0.,1.).astype('f'),cv.COLOR_RGB2LAB)
    delta=np.linalg.norm(lab(goal)-lab(image),axis=-1)
    y0,y1=goal@LUMA,image@LUMA
    d=abs(y0-y1)
    def error(p,cols):
        zones={k:m&cols for k,m in p.items()}
        costs={k:float(delta[m].mean()) for k,m in zones.items()}
        eye=zones['iris']|zones['pupil']|zones['white']
        tail=np.arange(78,100,3)
        costs['tail']=float(np.mean(np.abs(np.percentile(y1[eye],tail)-np.percentile(y0[eye],tail))))+.008
        costs['profile']=float(d[eye].mean())
        costs['loss']=sum(opt['weight'][k]*costs[k] for k in opt['weight'])
        return costs
    return {group:[error(p,keep) for p in parts] for group,keep in columns.items()}


def matrix(src,lab,view,opt=OPT):
    from .incident_layers import pixels
    from scipy.ndimage import gaussian_filter
    diff,metrics=isolate(src,lab,False)
    root=lab/'linear'
    spec=read(root/'spec.json')
    data=read(root/'groups.json')
    if data['view']!='Standard':
        raise ValueError('Uncalibrated camera transfer')
    names={k:v for k,v in spec['sources'].items() if k.startswith('Panel')}
    fields=np.concatenate([diff,np.stack([pixels(root/(k+'.exr')) for k in names],axis=-1)],axis=-1)
    source=pixels(root/'Combined.exr')
    camera=data['gamma'],data['exposure']
    blur=lambda t:gaussian_filter(t,(.47,.47)+(0.,)*(t.ndim-2))
    return list(names.values()),blur(source),blur(fields),camera,metrics


def estimate(src,lab,view,opt=OPT):
    from .irradiance import display
    from .transport import LUMA
    names,source,fields,camera,diagnostic=matrix(src,lab,view,opt)
    ctx=context(lab,view)
    goal,parts,columns=ctx
    active=weights(parts,columns['fit'])
    rows=[]
    ratios=[]
    for side in parts:
        ratio={}
        for part,m in side.items():
            power=LUMA@fields[m].mean(axis=0)
            total=source[m].mean(0)@LUMA
            ratio[part]=dict(zip(['hdri','fill',*names],(power/total).tolist()))
        ratios.append(ratio)
    for prior in [None,*opt['prior']]:
        if prior is not None:
            x,proof=invert(goal,source,fields,active,*camera,prior,opt)
        else:
            x,proof=np.zeros(fields.shape[-1]),{}
        for fraction in ([.72,1.] if prior is not None else [0.]):
            action=gains(names,x,fraction,opt)
            image=display(source+fraction*np.einsum('...k,k->...',fields,x),*camera)[0]
            row=score(ctx,image,opt)
            rows.append(dict(trial=action,predicted=row,solve=proof,prior=prior,fraction=fraction))
    return dict(input=digest(src/'portrait.blend'),mask=digest(lab/'parts.png'),photo=view['row']['sha256'],
                options=opt,ratios=ratios,radiance=diagnostic,rows=rows)


def calibrate(src,lab,view,opt=OPT):
    from .runtime import blender
    from .production_batches import on
    from . import reflected_eye,emitter_balance as balance
    if len(view.get('ann',{}).get('iris',[]))!=2 or 'native' not in read(src/'params.json'):
        raise Unavailable('Need a calibrated portrait and a pair of iris observations')
    doc=lab/'registration.json'
    path=lab/'parts.png'
    model=src/'portrait.blend'
    with on('CPU'):
        if not doc.is_file():
            tmp=lab/'parts.partial.png'
            blender('Transmitted eye regions','probe_ocular',tmp,file=model,log=lab/'parts.log')
            tmp.replace(path)
            write(doc,dict(model=digest(model),parts=digest(path),script=digest(ROOT/'scripts/probe_ocular.py')))
        if read(doc)!=dict(model=digest(model),parts=digest(path),script=digest(ROOT/'scripts/probe_ocular.py')):
            raise ValueError('Changed visibility map')
        cfg=read(src/'params.json')
        groups=reflected_eye.lightgroups(cfg)
        balance.measure(src,lab/'linear',view,False,dict(params=[0,0.,0.,0.]),groups,
                         dict(balance.OPT,seed=opt['seed'],samples=opt['calibration']))
    isolate(src,lab,True)
