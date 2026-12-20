"""Recover a sparse family of diffuse, area and bounce lights from linear EXR probes."""
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
import cv2 as cv
import numpy as np
from scipy.optimize import nnls
from .common import CP,ROOT,read,write
from .evaluate import sample_regions
from .runtime import blender
from .regions import linear

SPEC=read(ROOT/'configs/illumination.json')


def irls(a,y,w,prior=None,regularization=.000028):
    # Each row is a single pixel irradiance. Use a robust loss so specular
    # glints never dominate whole-face colour or lamp placement.
    n,m=a.shape
    reg=np.sqrt(n*regularization)
    penalty=np.eye(m)*reg
    unit=np.zeros(m) if prior is None else prior
    x=unit.copy()
    scale=np.sqrt(np.maximum(.021,y)+.018)
    for _ in range(7):
        e=abs(a@x-y)/scale
        s=np.sqrt(w*np.minimum(1.,.068/(e+1.e-5)))/scale
        x=nnls(np.vstack([s[:,None]*a,penalty]),np.r_[s*y,unit*reg],maxiter=12*m)[0]
    return x


def sparse_lights(probes,target,weights,max_lamps=6):
    probes=probes.astype(float)
    target=target.astype(float)
    w=weights.astype(float)
    # Fit luminous output first. Individual spectra can move over a
    # constrained, near-neutral interval to reproduce the camera cast.
    lum=np.array([.299,.587,.114])
    gray=np.einsum('ijk,j->ik',probes,lum)
    aim=target@lum
    x=irls(gray,aim,w)
    contribution=x*np.sqrt(np.average(gray**2,weights=w,axis=0))
    use=np.argsort(-contribution)[:max_lamps]
    use=use[contribution[use]>max(1.e-7,contribution.max()*.008)]
    if not len(use):
        raise ValueError('The isolated light probes are black')
    white=irls(gray[:,use],aim,w)
    result=np.zeros((3,len(x)))
    for k in range(3):
        fit=irls(probes[:,k,use],target[:,k],w,white,.0032)
        result[k,use]=np.clip(fit,white*.70,white*1.30)
    return result


def solve(folder,view):
    source=folder/'dome'
    if not (source/'basis.json').is_file():
        blender('calibration','probe_dome',file=folder/'portrait.blend',log=folder/'dome.log')
    probes=read(source/'basis.json')
    fields=[]
    for lamp in probes:
        img=cv.imread(str(source/lamp['path']),-1)
        if img is None or not np.isfinite(img).all():
            raise ValueError('Expected local floating point EXR response '+lamp['path'])
        h,w=img.shape[:2]
        dims=w//2,h//2
        fields.append(cv.resize(img[:,:,::-1],dims,interpolation=cv.INTER_AREA))
    a=np.stack(fields,-1)
    y=cv.resize(linear(view['rgb'].astype('f')/255.),dims,interpolation=cv.INTER_AREA)
    parts=sample_regions(view)
    weights=(1.*parts['skin']+.42*parts['beard']+.50*parts['lips']+.53*parts['periocular']
             +.11*parts['brows']+.04*parts['hair']+.15*parts['eyes'])
    weights=cv.resize(weights.astype('f'),dims,interpolation=cv.INTER_AREA)
    fit=weights>.02
    gains=sparse_lights(a[fit],y[fit],weights[fit],SPEC['max_lights'])
    lamps=[]
    for i,l in enumerate(probes):
        rgb=gains[:,i]*l['color']
        scale=rgb.max()
        if scale<.003:
            continue
        lamps.append({**l,'energy':scale*l['energy'],'color':rgb/scale})
    predicted=np.einsum('nkl,kl->nk',a[fit],gains)
    return lamps,dict(gains=gains,mean_abs_linear_fit=abs(predicted-y[fit]).mean(),
                      observations=int(fit.sum()),available=len(probes),used=len(lamps))


def proposal(parent,folder,cfg,view):
    """Reconstruct the incident light using spectrally constrained robust nonnegative regression."""
    lamps,fit=solve(parent,view)
    cfg['light']['calibrated']=lamps
    write(folder/'radiance.json',fit)
    return dict(lamps=lamps,fit=fit)


def criterion(parent,folder,before,after):
    region='skin'
    a=before['regions'][region]
    b=after['regions'][region]
    return b['delta_e76']<a['delta_e76'],dict(previous=a['delta_e76'],current=b['delta_e76'])


def select_response(probes,observed,weight,options):
    """Separate a nonlinear camera response from linear radiance superposition."""
    from .regions import srgb
    use=np.arange(len(observed))%7!=0
    records=[]
    exposure=options['capture_exposure']
    selected=None
    for gamma in options['gamma']:
        scene_linear=linear(observed**gamma)/2.**exposure
        gains=sparse_lights(probes[use],scene_linear[use],weight[use],options['max_lights'])
        projected=np.einsum('nkl,kl->nk',probes[~use],gains)
        predicted=np.clip(srgb(projected*2.**exposure),0.,1.)**(1./gamma)
        error=np.abs(predicted-observed[~use])
        quality=np.average(np.minimum(error,.14).mean(axis=1),weights=weight[~use])
        row=dict(gamma=gamma,error=quality,exposure=exposure,active=int(np.count_nonzero(gains.max(axis=0))))
        records.append(row)
        if selected is None or quality<selected['error']:
            selected={**row,'gains':gains}
    return selected,records


def shadow_fit(parent,folder,cfg,view):
    """Scan small overhead and side sources in Cycles. Fit the camera tone and sparse illuminants together."""
    from .finish_skin import shading_field
    source=parent/'shadow_lights'
    opt=read(ROOT/'configs/shadow_lights.json')
    if not (source/'basis.json').is_file():
        blender('area-scan','probe_dome','shadow_lights',file=parent/'portrait.blend',log=parent/'dome.log')
    lamps=read(source/'basis.json')
    parts=sample_regions(view)
    weights=(parts['skin']*1.+.40*parts['beard']+.37*parts['lips']+.72*parts['periocular']
             +.33*parts['brows']+.22*parts['eyes']+.125*parts['hair']+.18*parts['glasses'])
    weights+=np.maximum(parts['cheek_left'],parts['cheek_right'])*.25
    weights+=shading_field(view)*2.48
    probes=[]
    for lamp in lamps:
        im=cv.imread(str(source/lamp['path']),-1)
        if im is None or not np.isfinite(im).all():
            raise ValueError('Invalid Cycles light response')
        h,w=im.shape[:2]
        if not probes:
            dims=(w//2,h//2)
            ww=cv.resize(weights.astype('f'),dims,interpolation=cv.INTER_AREA)
            valid=ww>.04
            rgb=cv.resize(view['rgb'].astype('f')/255.,dims,interpolation=cv.INTER_AREA)
        probes.append(cv.resize(im[:,:,::-1],dims,interpolation=cv.INTER_AREA)[valid])
    basis=np.stack(probes,-1)
    stride=max(1,len(basis)//21000)
    match,records=select_response(basis[::stride],rgb[valid][::stride],ww[valid][::stride],opt)
    result=dict(response=match,candidates=records,probes=len(lamps),
                check='Error on spatial samples excluded from the scale solve in the same photograph.')
    cfg['camera'].update(gamma=match['gamma'],exposure=match['exposure'])
    chosen=[]
    for i,light in enumerate(lamps):
        value=match['gains'][:,i]*light['color']
        norm=value.max()
        if norm>.001:
            chosen.append({**light,'energy':norm*light['energy'],'color':value/norm})
    cfg['light']['calibrated']=chosen
    cfg['light']['show_lamps']=False
    write(folder/'light_match.json',result)
    return dict(lights=chosen,response=records)
