"""Joint exposure and spectral fit with local contrast constraints on cast shadows."""
import os
import numpy as np
import cv2 as cv
from scipy.optimize import nnls
from .common import ROOT,read,write
from .feedback import load_rgb
from .regions import linear,srgb,blur
from .runtime import blender
from .evaluate import sample_regions
from .finish_skin import shading_field

LUMA=np.array([.222,.695,.083],'f')


def bandpass(x,bands):
    return blur(x,bands[0])-blur(x,bands[1])


def average(value,weight):
    return float(np.sum(weight*value)/max(1.e-9,weight.sum()))


def compare(observed,predicted,weight,penumbra,bands,contrast_gain):
    diff=observed-predicted
    error=average(np.minimum(.16,abs(diff)).mean(2),weight)
    contrast=average(abs(bandpass(diff@LUMA,bands)),penumbra)
    return dict(error=error+contrast_gain*contrast,pixel=error,contrast=contrast)


def fit(design,target,weight,prior,penalty,cut):
    """Robust nonnegative damped least squares with a small dense normal matrix."""
    A=np.ascontiguousarray(design,'d')
    y=np.asarray(target,'d')
    w=np.asarray(weight,'d')
    x=np.array(prior,'d')
    reg=np.eye(len(x))*(w.sum()*penalty+1.e-10)
    for i in range(7):
        robust=(1.+((A@x-y)/cut)**2)**(-.72) if i else np.ones_like(y)
        wa=A.T*(w*robust)
        gram=wa@A+reg
        rhs=wa@y+reg@prior
        L=np.linalg.cholesky(gram)
        x=nnls(L.T,np.linalg.solve(L,rhs),maxiter=len(x)*26)[0]
    return x


def responses(probes,bands):
    lum=np.einsum('hwci,c->hwi',probes,LUMA)
    # OpenCV filters have a channel limit and blur() downsamples very wide kernels.
    return lum,np.stack([bandpass(lum[:,:,j],bands) for j in range(lum.shape[2])],2)


def recover_lights(probes,observed,weights,local,cfg):
    """Use interleaved spatial blocks for a relative light test within this photograph."""
    bands=cfg['bands']
    contrast=cfg['contrast_gain']
    light,detail=responses(probes,bands)
    n=light.shape[2]
    y,x=np.mgrid[:light.shape[0],:light.shape[1]]
    held=((x//7+3*(y//7))%9==2)
    valid=(weights>.035)&~held
    ids=np.flatnonzero(valid)
    if not len(ids):
        raise ValueError('No visible material in this capture')
    rng=np.random.default_rng(183)
    if len(ids)>cfg['budget']:
        ids=rng.choice(ids,cfg['budget'],replace=False)
    def sample(a):
        return a.reshape(-1,*a.shape[2:])[ids]
    smooth_A=sample(light)
    detail_A=sample(detail)
    values=sample(probes)
    base_weight=sample(weights)
    fidelity=sample(local)
    sensor=cfg['capture_exposure']
    selected=None
    records=[]
    for gamma in cfg['gamma']:
        target=linear(observed**gamma)/2.**sensor
        lum=target@LUMA
        aim=sample(lum)
        band=sample(bandpass(lum,bands))
        # Linearize the residual in display rather than irradiance units.
        gain=1./np.sqrt(np.maximum(aim,.014)+.042)
        band_gain=np.sqrt(contrast*2.0)
        D=np.concatenate((smooth_A,detail_A*band_gain))*np.tile(gain,2)[:,None]
        t=np.r_[aim,band*band_gain]*np.tile(gain,2)
        w=np.r_[base_weight,fidelity]
        initial=fit(D,t,w,np.zeros(n),cfg['power_penalty'],.054)
        contribution=initial*np.sqrt(np.average(smooth_A**2,weights=base_weight,axis=0))
        use=np.argsort(-contribution)[:cfg['max_lights']]
        use=use[contribution[use]>.003*contribution.max()]
        if not len(use):
            raise ValueError('Irradiance probes have no signal')
        active=fit(D[:,use],t,w,initial[use],cfg['power_penalty'],.048)
        energy=np.zeros((3,n))
        for c in range(3):
            A=values[:,c,:][:,use]
            color=fit(A*gain[:,None],sample(target)[:,c]*gain,base_weight,active,
                      cfg['color_penalty'],.064)
            energy[c,use]=np.clip(color,active*.69,active*1.31)
        projected=np.einsum('hwci,ci->hwc',probes,energy.astype('f'))
        predicted=np.clip(srgb(projected*2.**sensor),0.,1.)**(1./gamma)
        scores=compare(observed,predicted,weights*held,local*held,bands,contrast)
        score=dict(**scores,gamma=gamma,exposure=sensor,active=len(use),
                   held_out=int(np.count_nonzero(held&(weights>.035))),fitted=len(ids))
        records.append(score)
        if selected is None or score['error']<selected['error']:
            selected={**score,'gains':energy.copy()}
    return selected,records


def importance(view):
    parts=sample_regions(view)
    w=parts['skin']*1.+.95*parts['periocular']+.74*parts['lips']+.73*parts['beard']
    w+=.34*parts['brows']+.24*parts['eyes']+.18*parts['hair']+.12*parts['glasses']
    w+=.48*parts['nose']+.34*parts['cheek_left']+.34*parts['cheek_right']
    special=shading_field(view)
    local=.28*w+2.52*special+.58*parts['nose']+.47*parts['periocular']+.24*parts['lips']
    return w+special*1.69,local


def proposal(parent,folder,cfg,view):
    """Estimate source power and colour with cast-shadow contrast, diffuse pigment and held-out pixel blocks."""
    cv.setNumThreads(6)
    options=read(ROOT/'configs/skylight.json')
    directory=folder/'skylight'
    if not (directory/'basis.json').is_file():
        stage=parent/'skylight'
        if not (stage/'basis.json').is_file():
            blender('sky','probe_dome','skylight',file=parent/'portrait.blend',log=folder/'skylight.log')
        stage.rename(directory)
    lights=read(directory/'basis.json')
    os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
    fields=[]
    for lamp in lights:
        image=cv.imread(str(directory/lamp['path']),-1)
        if image is None or not np.isfinite(image).all():
            raise ValueError('Invalid light transport '+lamp['path'])
        h,w=image.shape[:2]
        size=(w//2,h//2)
        fields.append(cv.resize(image[:,:,::-1],size,interpolation=cv.INTER_AREA))
    probes=np.stack(fields,-1)
    def rescale(im):
        return cv.resize(im.astype('f'),size,interpolation=cv.INTER_AREA)
    target=rescale(view['rgb'])/255.
    w,local=map(rescale,importance(view))
    solution,scan=recover_lights(probes,target,w,local,options)
    enabled=[]
    for source,gain in zip(lights,solution['gains'].T):
        rgb=gain*source['color']
        level=rgb.max()
        if level>.001:
            enabled.append({**source,'energy':source['energy']*level,'color':rgb/level})
    cfg['camera'].update(exposure=solution['exposure'],gamma=solution['gamma'])
    cfg['light'].update(calibrated=enabled,show_lamps=False)
    cfg['quality']=options['validation_samples']
    record=dict(sources=enabled,chosen=solution,candidates=scan,observations=len(lights),
        sampling='Relative comparison using 7x7 blocks excluded from scale estimation, within one view.')
    write(folder/'transport.json',record)
    return record


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    weights,local=importance(view)
    opt=read(ROOT/'configs/skylight.json')
    px=view['row']['face_width_px']/710.
    truth=view['rgb'].astype('f')/255.
    def assess(folder):
        current=load_rgb(folder/'matched.png',truth.shape[1::-1])
        return compare(truth,current,weights,local,np.array(opt['bands'])*3.77*px,opt['contrast_gain'])
    a,b=map(assess,[parent,folder])
    return b['error']<a['error'],dict(previous=a,rendered=b)
