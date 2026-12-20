"""Evaluate flare, iris visibility and specular falloff in registered Cycles crops."""
import numpy as np
import cv2 as cv
from .common import ROOT,read,digest,write


def _prepare(guide,image,mask,scale):
    if (mask.dtype!=bool or guide.ndim!=2 or guide.shape!=mask.shape or image.shape!=mask.shape
        or not np.isfinite(scale) or scale<=0. or mask.sum()<150
        or not (np.isfinite(image).all() and np.isfinite(guide).all())):
        raise ValueError('Invalid registered lens region')
    return cv.GaussianBlur(image.astype(float),(0,0),.96*scale)


def _gradient(a,scale):
    return np.stack([cv.Sobel(a,-1,1,0),cv.Sobel(a,-1,0,1)],axis=-1)*(scale/8.)


def catch(guide,image,mask,scale):
    smooth=_prepare(guide,image,mask,scale)
    color=smooth[mask]
    origin=float(np.quantile(color,.20))
    light=color-origin
    top=float(np.quantile(light,.995))
    # Four-fold angular concentration rises when bright edges form a rectangle.
    rad=max(1,int(np.rint(scale*1.55)))
    safe=cv.erode(mask.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*rad+1,)*2))>0
    visible=safe&(smooth>=origin+max(12.,top*.28))
    gradients=_gradient(smooth,scale)[visible]
    energy=np.linalg.norm(gradients,axis=1)
    fourfold=0.
    if len(energy)>=10:
        angles=np.arctan2(gradients[:,1],gradients[:,0])
        fourfold=float(np.abs(np.sum(np.exp(4j*angles)*energy))/(energy.sum()+1.e-12))
    return dict(pixels=int(mask.sum()),iris_lower=origin,glint=top,
                bright_fraction=float((light>28.).mean()),median=float(np.median(color)),
                fourfold=fourfold,edge=float(np.quantile(energy,.9)) if len(energy) else 0.)


def eye_cost(stats):
    # Perceptual targets for this optional studio setup. These are not biological measurements.
    p=stats['glint']
    f=stats['bright_fraction']
    return (max(0.,50.-p)/50.+max(0.,p-105.)/100.+max(0.,f-.09)*1.65
            +max(0.,.012-f)*18.+stats['fourfold']*.26+max(0.,stats['edge']-10.)/65.)


def good_eye(stats):
    return (32.<=stats['glint']<=130. and .005<=stats['bright_fraction']<=.31
            and stats['pixels']>=150)


def veil(guide,image,mask,scale):
    v=_prepare(guide,image,mask,scale)-cv.GaussianBlur(guide.astype(float),(0,0),.96*scale)
    grad=np.linalg.norm(_gradient(v,scale)[mask],axis=1)
    return dict(pixels=int(mask.sum()),gradient=float(np.quantile(grad,.99)),
           tail=float(np.quantile(np.abs(v[mask]),.99)),mean=float(np.mean(np.abs(v[mask]))))


def better(original,candidate):
    return (candidate['passes'] and candidate['seed']==original['seed']
            and original['score']-candidate['score']>max(.012,.048*original['score']))


def supported(before,after,control,check):
    return (before['seed']!=control['seed'] and better(before,after) and better(control,check))


PROCESS=read(ROOT/'configs/portrait-glints.json')
VEIL=PROCESS['thresholds']


def registration(control,exposure,mask,scale):
    filtered=_prepare(control,exposure,mask,scale)
    original=cv.GaussianBlur(control.astype(float),(0,0),.96*scale)
    delta=np.abs(filtered[mask]-original[mask])
    def band(x):
        mid=cv.GaussianBlur(x,(0,0),2.7*scale)
        return float(np.mean(np.abs((x-mid)[mask])))
    texture=band(filtered)/max(band(original),1e-8)
    q95=float(np.percentile(delta,95))
    mae=float(delta.mean())
    passes=(mae<VEIL['mean_face_delta'] and q95<VEIL['p95_face_delta']
         and abs(texture-1.)<VEIL['texture_loss'])
    return dict(passes=passes,texture_ratio=texture,mae=mae,q95=q95)


def consensus(old,eyes,lenses):
    guard={}
    for k in 'RL':
        iris=eyes[k]
        ref=old[k]
        guard[k]=dict(brightness=good_eye(iris),
           visible=eye_cost(iris)<=eye_cost(ref)+VEIL['max_iris_loss'],
           shape=iris['fourfold']<=ref['fourfold']+VEIL['angle_limit'],
           lens=lenses[k]['tail']<20. and lenses[k]['gradient']<1.95)
    def average(terms):
        return .52*terms['R']+.48*terms['L']
    eye=average({k:eye_cost(v) for k,v in eyes.items()})
    glass=average({k:v['mean']/30.+v['tail']/100.+v['gradient']/14. for k,v in lenses.items()})
    w=VEIL['eye_weight']
    return dict(eye=eye,glass=glass,guard=guard,score=w*eye+(1.-w)*glass,
           passes=all(all(v.values()) for v in guard.values()))


def inspect(control,guide,exposure,observed):
    from .diffusion_rig import masks,CFG
    scale=observed['settings']['height']/CFG['fit']['height']
    regions=masks(guide.shape,observed['box'],observed['geometry'])
    old,eyes,lenses={},{},{}
    for k in 'RL':
        iris=regions['iris.'+k]&(guide<VEIL['iris_cut'])
        old[k]=catch(guide,control,iris,scale)
        eyes[k]=catch(guide,exposure,iris,scale)
        lenses[k]=veil(guide,exposure,regions['glass.'+k],scale)
    outside=~(regions['frame.R']|regions['frame.L'])
    background=registration(control,exposure,outside,scale)
    out=consensus(old,eyes,lenses)
    out['passes']=out['passes'] and background['passes']
    return dict(**out,seed=observed['settings']['seed'],outside=background,eyes=eyes,lenses=lenses)


def color_shift(ref,exposure,mask,scale):
    if (ref.shape!=exposure.shape or mask.dtype!=bool or ref.shape!=(*mask.shape,3)
        or mask.sum()<150 or not np.isfinite([ref,exposure]).all() or scale<=0):
        raise ValueError('Mismatched color measurements')
    field=cv.GaussianBlur(exposure.astype(float)-ref,(0,0),1.1*scale)
    span=np.ptp(field[mask],axis=-1)
    return dict(p99=float(np.percentile(span,99.)),tail=float(np.percentile(span,99.5)),
                tint=float((span>18.).mean()))


def color_gate(measurement,baseline,observation):
    valid={}
    for k,ref in baseline.items():
        v=observation[k]
        valid[k]=(v['p99']<=ref['p99']+VEIL['chroma_p99_delta']
          and v['tail']<=ref['tail']+VEIL['chroma_tail_delta']
          and v['tint']<=ref['tint']+VEIL['chroma_fraction_delta'])
    chroma=float(np.mean([v['p99']/80.+v['tail']/180.+v['tint']*4 for v in observation.values()]))
    a=VEIL['chroma_weight']
    return dict(measurement,luma_score=measurement['score'],luma_ok=measurement['passes'],
         passes=measurement['passes'] and all(valid.values()),tint_guard=valid,tints=observation,
         chroma=chroma,score=(1.-a)*measurement['score']+a*chroma)


def cast(guide,source,exposure,observed):
    from .diffusion_rig import masks,CFG
    scale=observed['settings']['height']/CFG['fit']['height']
    region=masks(guide.shape,observed['box'],observed['geometry'])
    def film(path):
        return cv.imread(str(path),cv.IMREAD_UNCHANGED).astype('f')/257.
    ref=film(source)
    face=film(exposure)
    return {k:color_shift(ref,face,region['iris.'+k]&(guide<VEIL['iris_cut']),scale) for k in 'RL'}


def meter(base,stage,candidates):
    from .room_cases import shoot
    _,original=shoot(base,stage,'base','base')
    _,off=shoot(base,stage,'dark','dark')
    result={}
    for k,(angle,lamps) in {'base':('base',{}),**candidates}.items():
        shot,frame=shoot(base,stage,k,angle,lamps)
        row=inspect(original,off,frame,shot)
        folder=base/stage/k
        tint=cast(off,base/stage/'dark/portrait.png',folder/'portrait.png',shot)
        if k=='base':
            neutral=tint
        row=color_gate(row,neutral,tint)
        output=dict(**row,key=k,stage=stage,rotation=angle,lamps=lamps,
           capture=digest(folder/'capture.json'),color=shot['image'],blend=shot['model'],
           script=digest(__file__),config=digest(ROOT/'configs/portrait-glints.json'))
        path=folder/'observation.json'
        write(path,output)
        result[k]=output
        print('Measured',stage,k,round(output['score'],5),'guards',output['passes'],
                'visible',round(output['eye'],5),'lens',round(output['glass'],5),flush=True)
    return result


def finalists(recipes,rows,count):
    ok=[k for k in recipes if better(rows['base'],rows[k])]
    return {k:recipes[k] for k in sorted(ok,key=lambda k:(rows[k]['score'],k))[:count]}


def combine(recipes,rows,count):
    angles=finalists({k:v for k,v in recipes.items() if not v[1]},rows,count)
    profiles=finalists({k:v for k,v in recipes.items() if v[1]},rows,count)
    return {k+'_'+n:(p[0],q[1]) for k,p in angles.items() for n,q in profiles.items()}


def judged(pairs):
    return (len(pairs)==3 and len({p['seed'] for p,q in pairs})==3
            and supported(*pairs[0],*pairs[1]) and better(*pairs[2]))


def trial():
    from .room_cases import options
    from .diffuser import REPORTS
    base,angles=options()
    rotations={k:(k,{}) for k in angles if k not in ('base','dark')}
    lamps={k:('base',v) for k,v in PROCESS['training'].items()}
    fit=rotations|lamps
    records=meter(base,'fit',fit)
    combined=combine(fit,records,PROCESS['combine'])
    if combined:
        records.update(meter(base,'fit',combined))
    scripts={k:digest(ROOT/'scripts'/(k+'.py')) for k in ['glint_review','room_cases','diffusion_rig']}
    history=dict(path=str(base.relative_to(ROOT)),rig=digest(base/'rig.json'),config=PROCESS,
         config_sha=digest(ROOT/'configs/portrait-glints.json'),code=scripts,fit=records,
         held={},review={},finalists={},adopt=None)
    goal=REPORTS/'control.json'
    chosen=finalists(fit|combined,records,PROCESS['validate'])
    history['finalists']=chosen
    write(REPORTS/'screening.json',history)
    if chosen:
        cross=meter(base,'held',chosen)
        history['held']=cross
        final={k:v for k,v in chosen.items()
               if supported(records['base'],records[k],cross['base'],cross[k])}
        if final:
            proof=meter(base,'review',final)
            history['review']=proof
            accepted=[k for k in final if judged([(d['base'],d[k]) for d in (records,cross,proof)])]
            history['adopt']=min(accepted,key=lambda k:(cross[k]['score'],k),default=None)
    write(goal,history)
    print('Studio lighting result',history['adopt'],flush=True)
    return history


if __name__=='__main__':
    trial()
