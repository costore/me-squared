"""Infer light and dark shafts using simultaneous calibrated Cycles measurements."""
import numpy as np
import cv2 as cv
from scipy import sparse
from .common import CP,ROOT,read,write,digest
from .regions import smooth,blur
from .feedback import load_rgb
from .transport import LUMA
from .finesse import GuideFailure
from . import strand_codes as codes

OPT=read(ROOT/'configs/strand-codes.json')


def supports(view,key):
    from .whisker_field import territories
    from .filament_fit import decision_mask
    region=decision_mask(view,key)
    ann=view['ann']
    scale=view['row']['face_width_px']/710.
    if key=='beard' and 'lip_upper' in ann and 'alar' in ann:
        bands=territories(region.shape,ann['lip_upper'],ann['alar'],scale)
        region=np.maximum(region,bands['body'])
    return region,scale


def prepare(parent,folder,view,key='beard',opt=OPT):
    from .coverage import read_hair
    from .hair_density import footprint
    from .anchor import Contact
    from .raster import sample
    from .camera import Camera
    cfg=read(parent/'params.json')
    style=cfg['optical_scene']['filament'][key]
    if digest(CP/style['file'])!=style['sha']:
        raise ValueError('Missing source pigmentation')
    base=np.load(CP/style['file'])
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    p,r=read_hair(parent,key)
    w,h=view['rgb'].shape[1::-1]
    xy=cam.project(p)
    region,scale=supports(view,key)
    active=sample(region,xy).max(1)
    # Account for the portion of each curve hidden by the displaced skin.
    skin=Contact.surface(CP/cfg['material']['bake_dir'])
    depth,_=skin.distance(p)
    fraction=smooth((depth+r)/(2*r+.00001))
    width=2*r*cam.f/cam.depth(p)
    fraction*=active[:,None]
    y,x=np.nonzero(region>.004)
    if not len(x):
        raise GuideFailure('No visible region for shaft response')
    pad=round(opt['guard_px']*scale)
    a,b,c,d=max(0,x.min()-pad),max(0,y.min()-pad),min(w,x.max()+1+pad),min(h,y.max()+1+pad)
    shape=(d-b,c-a)
    f=footprint(xy-[a,b],width,fraction,shape,1.)
    p=codes.footprint_blur(f,shape,opt['optical_spread_px']*scale)
    area=p.sum(axis=0).A1
    eligible=(area>opt['min_area']*scale**2)&(active>.45)
    if eligible.sum()<opt['min_fibres']:
        raise GuideFailure('Too few resolvable shafts')
    p=p[:,eligible].tocsr()
    p.data[p.data<.00052]=0.
    p.eliminate_zeros()
    confidence=smooth((active-.34)/.51)*eligible
    low,high=codes.range_for(base,confidence,opt['probe_white'])
    count=opt['code_count']
    labels=codes.assignment(p,count)
    had=codes.modulation(labels,count)
    rng=np.random.default_rng(opt['seed'])
    state=np.vstack([had,rng.choice([-1.,1.],size=(2,len(labels)))])
    patterns=np.broadcast_to(base,(len(state)+1,len(base))).copy()
    patterns[1:,eligible]=np.where(state>0.,high[eligible],low[eligible])
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'patterns.npy'
    np.save(path,patterns.astype('f'))
    sparse.save_npz(folder/'coverage.npz',p)
    np.savez_compressed(folder/'meta.npz',ids=np.where(eligible)[0],labels=labels,
                 area=area[eligible],xy=xy[eligible]-[a,b],mask=region[b:d,a:c],scale=scale,
                 low=low[eligible],high=high[eligible])
    spec=dict(sha=style['sha'],portrait=digest(parent/'portrait.blend'),patterns=digest(path),
              metadata=digest(folder/'meta.npz'),support=digest(folder/'coverage.npz'),
              config=opt,seed=opt['seed'],samples=opt['probe_samples'],box=[a,b,c,d],wh=[w,h],
              region=key,selected=int(eligible.sum()))
    write(folder/'codes.json',spec)
    return spec


def capture(parent,folder,view,key='beard',opt=OPT):
    from .runtime import blender
    path=folder/'codes.json'
    if not path.is_file():
        prepare(parent,folder,view,key,opt)
    row=read(path)
    for k,file in [('portrait',parent/'portrait.blend'),('metadata',folder/'meta.npz'),
                   ('support',folder/'coverage.npz'),('patterns',folder/'patterns.npy')]:
        if row[k]!=digest(file):
            raise ValueError('Mismatched calibration of '+k)
    if row['config']!=opt or row['region']!=key:
        raise ValueError('Different fibre calibration settings')
    status=folder/'status.json'
    if not status.is_file() or read(status)['spec']!=digest(path):
        blender('multiplexed '+key,'probe_codes',folder,file=parent/'portrait.blend',log=folder/'cycles.log')
    results=read(status)
    if results['spec']!=digest(path) or len(results['rows'])!=opt['code_count']+3:
        raise ValueError('Incomplete Walsh exposures')
    for i,s in enumerate(results['rows']):
        if s!=dict(index=i,sha=digest(folder/('%03d.png'%i)),spec=results['spec']):
            raise ValueError('Contaminated Walsh exposures')
    return row


def photometric(error,weight,sigma,direct,detail,k,denom=None):
    """Robust residual and exact adjoint of the training-only normalized convolution."""
    def soften(field):
        return cv.GaussianBlur(field,(0,0),sigma,borderType=cv.BORDER_CONSTANT)
    if denom is None:
        denom=np.maximum(.001,soften(weight))
    q=error-soften(weight*error)/denom
    a=np.hypot(k,error)
    b=np.hypot(k,q)
    score=k*np.sum(weight*(direct*(a-k)+detail*(b-k)))
    hf=k*weight*q/b
    g=direct*k*weight*error/a+detail*(hf-weight*soften(hf/denom))
    return score,g


def invert(B,target,weight,low,high,px,opt=OPT):
    from scipy.optimize import minimize
    if (target.shape!=weight.shape or np.any(low>0.) or np.any(high<0.) or low.shape!=high.shape or
           B.shape!=(weight.size,low.size) or not np.all(np.isfinite(target))):
        raise ValueError('Invalid bounds or visibility dimensions for hair fitting')
    target=target.astype('d')
    v=weight.astype('d')
    sigma=px*opt['regularizer_band_px']
    denom=np.maximum(.001,cv.GaussianBlur(v,(0,0),sigma,borderType=cv.BORDER_CONSTANT))
    A=B.astype('d')
    col=A.power(2).T@v.ravel()
    power=col.mean()+.00001
    penalty=opt['ridge']*(col+power)
    def cost(x):
        error=(A@x).reshape(v.shape)-target
        f,g=photometric(error,v,sigma,opt['highpass_weight'],opt['detail_weight'],opt['huber'],denom)
        norm=np.hypot(.014,x)
        f+=np.sum(.5*penalty*x*x+opt['sparsity']*power*(norm-.014))
        grad=A.T@g.ravel()+penalty*x+opt['sparsity']*power*x/norm
        return f,grad
    start=np.zeros(low.shape,'d')
    solution=minimize(cost,start,jac=True,method='L-BFGS-B',bounds=np.stack([low,high],1),
               options=dict(maxiter=opt['max_iterations'],ftol=1.e-10,gtol=1.e-7))
    if not np.all(np.isfinite(solution.x)):
        raise ValueError('Non-finite filament fit')
    return solution.x,dict(loss=[cost(start)[0],cost(solution.x)[0]],status=solution.message,
                          steps=solution.nit,energy=power)


def bounds(base,vote,span,opt=OPT):
    if not np.all((vote>=0.)&(vote<=1.)&(base>=0.)&(base<=1.)&(span>0.)):
        raise ValueError('Invalid range or highlight support')
    pale=opt['ordinary_cap']+(opt['pale_cap']-opt['ordinary_cap'])*vote
    return -np.minimum(1.,base/span),np.clip((pale-base)/span,0.,1.)


def training_image(source,valid,scale):
    weight=valid.astype('f')
    restored=blur(source*weight,scale)/np.maximum(.001,blur(weight,scale))
    return np.where(valid,source,restored)


def prediction(B,images,pigments,span,weight):
    v=(pigments[1:]-pigments[0])/span
    prediction=v@B.T
    data=images[1:]-images[0]
    mass=np.broadcast_to(weight.ravel(),prediction.shape)
    def dot(a,b):
        return np.sum(a*b*mass)
    numerator=np.sum(abs(prediction-data)*mass)
    den=np.sum(abs(data)*mass)
    return dict(weighted_mae=numerator/max(1.e-10,mass.sum()),fractional_error=numerator/max(den,1.e-10),
                cosine=dot(prediction,data)/max(1.e-10,np.sqrt(dot(prediction,prediction)*dot(data,data))),
                predicted_amplitude=dot(prediction,prediction)/max(dot(data,data),1.e-10))


def training_layout(shape,scale):
    y,x=np.ogrid[:shape[0],:shape[1]]
    grain=max(1,round(float(scale)))
    return ((x//grain+3*(y//grain))%7<5)


def inputs(folder,view):
    request=read(folder/'codes.json')
    a,b,c,d=request['box']
    obs=view['rgb'][b:d,a:c].astype('f')/255.@LUMA
    meta=dict(np.load(folder/'meta.npz'))
    B=sparse.load_npz(folder/'coverage.npz')
    region=meta['mask']
    coverage=(B.sum(axis=1).A1).reshape(region.shape)
    weight=region*smooth(coverage/.135)
    keep=training_layout(region.shape,meta['scale'])
    return obs,B,weight,meta,keep


def solve(folder,view,opt=OPT):
    from .groom_fit import silver_fraction
    from .filament_fit import highlights
    from .generate_textures import png
    cv.setNumThreads(5)
    request=read(folder/'codes.json')
    observed,A,weight,meta,train=inputs(folder,view)
    a,b,c,d=request['box']
    ids=meta['ids']
    span=meta['high']-meta['low']
    px=float(meta["scale"])
    patterns=np.load(folder/'patterns.npy')
    values=patterns[:,ids]
    plate=np.stack([(load_rgb(folder/('%03d.png'%i),request['wh'])[b:d,a:c]@LUMA).ravel()
                       for i in range(len(values))])
    B,stats=codes.recover(plate[1:-2],A,meta['labels'],noise=opt['read_noise'])
    held=[0,len(plate)-2,len(plate)-1]
    check=prediction(B,plate[held],values[held],span,weight)
    stats.update(holdout_exposures=check)
    # Only the train pixels of the photograph contribute to the per-shaft highlight evidence.
    photo=training_image(observed,train,px)
    response,axis=highlights(photo,meta['mask'],px)
    vote=silver_fraction(response,axis,meta['xy'],*opt['brightness_votes'])
    base=plate[0].reshape(observed.shape)
    low,high=bounds(values[0],vote,span,opt)
    low=np.maximum(low,(meta['low']-values[0])/span)
    high=np.minimum(high,(meta['high']-values[0])/span)
    u,solver=invert(B,photo-base,weight*train,low,high,px,opt)
    updated=patterns[0].copy()
    updated[ids]=np.clip(values[0]+u*span,0.,1.)
    forecast=base+(B@u).reshape(observed.shape)
    def quality(image,keep):
        w=weight*keep
        residual=image-observed
        return photometric(residual,w,px*opt['regularizer_band_px'],opt['highpass_weight'],
                           opt['detail_weight'],opt['huber'])[0]/w.sum()
    validation={k:[quality(img,mask) for img in [base,forecast]] for k,mask in
             [('train',train),('held',~train)]}
    stats.update(solver=solver,photometric=validation,
             gain=1.-validation['held'][1]/validation['held'][0],
             strong_tone=int((vote>.5).sum()),selected=len(ids),
             brighter=int((updated-patterns[0]>.014).sum()),
             darker=int((updated-patterns[0]<-.014).sum()),
             mean_change=float((updated-patterns[0]).mean()),
             pale_before_after=[int(np.sum(a>.42)) for a in [patterns[0],updated]],
             explanation='A linearized material response. The independent camera rerender is evaluated separately.')
    np.save(folder/'pigment.npy',updated)
    write(folder/'solve.json',stats)
    preview=np.concatenate([np.clip(t,0.,1.) for t in [observed,base,forecast]])
    png(folder/'forecast.png',preview)
    return stats


def verdict(stats,opt=OPT):
    full,held,bright,fine,bias=(stats[k] for k in ['all','held','highlights','narrow','mean_bias'])
    return (full[1]<full[0] and held[1]<held[0] and bright[1]<=bright[0]*1.015 and
            fine[1]<=fine[0]*1.008 and bias[1]<bias[0]+opt['max_bias'])


def compare(parent,folder,view,lab,opt=OPT):
    request=read(lab/'codes.json')
    target,_,weight,meta,train=inputs(lab,view)
    a,b,c,d=request['box']
    images=[load_rgb(p/'matched.png',request['wh'])[b:d,a:c]@LUMA for p in [parent,folder]]
    px=float(meta["scale"])
    def robust(img,w):
        return photometric(img-target,w,px*opt['regularizer_band_px'],opt['highpass_weight'],
                           opt['detail_weight'],opt['huber'])[0]/w.sum()
    def detail(image):
        return image-blur(image,1.67*px)
    def loss(array):
        return float(np.sum(array*weight)/weight.sum())
    def bright(x):
        return np.maximum(0.,detail(x)-.016)
    values=dict(all=[robust(z,weight) for z in images],held=[robust(z,weight*(~train)) for z in images],
         highlights=[loss(abs(bright(z)-bright(target))) for z in images],
         narrow=[loss(abs(detail(z)-detail(target))) for z in images],
         mean_bias=[abs(loss(z-target)) for z in images])
    return verdict(values,opt),values


def proposal(parent,folder,cfg,view):
    """Vary existing beard pigments in 32 orthogonally coded Cycles exposures. Decode only locally overlapping silhouettes. Check two independent combinations before optimizing per-curve pigmentation, then verify via an unchanged full camera exposure."""
    lab=folder/'codes'
    capture(parent,lab,view)
    record=solve(lab,view)
    control=record['holdout_exposures']
    if (control['weighted_mae']>OPT['max_test_error'] or control['cosine']<LIMIT['min_cosine'] or
            control['fractional_error']>LIMIT['max_relative']):
        raise GuideFailure('Calibration did not predict the two independent test exposures')
    if record['gain']<OPT['minimum_gain']:
        raise GuideFailure('No material evidence for altering shaft reflectance')
    tone,path=bracket(parent,folder,view)
    cfg['optical_scene']['filament']['beard'].update(file=str(path.relative_to(CP)),sha=digest(path))
    cfg['quality']=OPT['samples']
    return dict(fit=record,optical_check=tone,options=OPT)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .stubble import compare as feature_guard
    ok,values=compare(parent,folder,selected()[0],folder/'codes')
    global_ok,info=feature_guard(parent,folder,before,after,OPT)
    return ok and global_ok,dict(**info,measurements=values)


LIMIT=read(ROOT/'configs/pale-response.json')


def limit_response(prior,solution,controls):
    """Conserve the brightest core of measured ridges while limiting changes to dark hair."""
    cap,negative,start,gain=controls
    if not (0.<cap<=start<=1. and 0.<=negative<=1. and 0.<=gain<=1.):
        raise ValueError('Unbounded hair pigment')
    delta=solution-prior
    return (prior+negative*np.minimum(delta,0.)+np.clip(delta,0.,cap)+
                       gain*np.maximum(delta-start,0.)).astype(prior.dtype)


def select_tone(rows,limits=LIMIT):
    baseline=rows[0]
    safe=[i for i,row in enumerate(rows)
            if row['train']<=baseline['train']*(1.-limits['min_reduction']) and
            row['bias']<=baseline['bias']+limits['bias_tolerance'] and
            row['highlights']<=baseline['highlights']*limits['max_highlight_ratio']]
    return min(safe or [0],key=lambda i:rows[i]['train'])


def bracket(parent,folder,view,limits=LIMIT):
    from .runtime import blender
    lab=folder/'codes'
    target,_,weight,m,train=inputs(lab,view)
    trial=folder/'response'
    trial.mkdir(exist_ok=True)
    raw=np.load(lab/'pigment.npy')
    prior=np.load(lab/'patterns.npy')[0]
    sequence=np.stack([prior]+[limit_response(prior,raw,k) for k in limits['controls']])
    file=trial/'patterns.npy'
    np.save(file,sequence)
    spec=read(lab/'codes.json')
    spec.update(samples=limits['samples'],seed=limits['seed'],patterns=digest(file),limit=limits)
    instruction=trial/'codes.json'
    write(instruction,spec)
    path=trial/'status.json'
    if not path.exists() or read(path)['spec']!=digest(instruction):
        blender('shaft response validation','probe_codes',trial,file=parent/'portrait.blend',log=trial/'cycles.log')
    shots=read(path)
    if shots['spec']!=digest(instruction) or len(shots['rows'])!=len(sequence):
        raise ValueError('Missing validation series')
    a,b,c,d=spec['box']
    px=float(m['scale'])
    use=weight*train
    def peaks(x):
        return np.maximum(0.,x-blur(training_image(x,train,px),1.67*px)-.016)
    def score(z,v):
        return photometric(z-target,v,px*OPT['regularizer_band_px'],OPT['highpass_weight'],
                               OPT['detail_weight'],OPT['huber'])[0]/v.sum()
    results=[]
    for i,frame in enumerate(shots['rows']):
        image=trial/('%03d.png'%i)
        if frame!=dict(spec=shots['spec'],index=i,sha=digest(image)):
            raise ValueError('Stale optical test')
        y=load_rgb(image,spec['wh'])[b:d,a:c]@LUMA
        bias=abs(np.average(y-target,weights=use))
        high=np.average(abs(peaks(y)-peaks(target)),weights=use)
        results.append(dict(index=i,bias=bias,train=score(y,use),held=score(y,weight*(~train)),highlights=high))
    choice=select_tone(results,limits)
    report=dict(scores=results,choice=choice,limits=limits,measured=shots['spec'])
    write(trial/'selection.json',report)
    if choice==0 or results[choice]['held']>=results[0]['held']:
        raise GuideFailure('No supported pigmentation under a changed random seed')
    output=folder/'reflectance.npy'
    np.save(output,sequence[choice])
    return report,output


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .feedback import WORK
    source=WORK/read(WORK/'mount.json')['best']
    origin=read(source/'params.json')
    reason='' if 'beard' in origin['optical_scene'].get('filament',{}) else 'No registered stubble'
    search(sys.modules[__name__],'mount','codes','p128_codes','face front bare_face left45 right45',
           reason,errors=(GuideFailure,))
