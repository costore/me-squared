"""Estimate the shared illumination and its cast shadows with the inserted glasses present."""
import os
import numpy as np
import cv2 as cv
from .common import ROOT,CP,write,read,digest
from .runtime import blender
from .regions import linear,srgb,smooth,blur,inflate,masks
from .feedback import WORK,load_rgb
from .evaluate import sample_regions
from .transport import LUMA,fit,average
from .reflectance import protected


def sample_layout(lamps,cfg):
    lights=[]
    prior=[]
    ambient=np.zeros(3)
    def disk(position,center,size,gain):
        lights.append(dict(position=position,target=center,diameter=size,energy=cfg['energy']))
        prior.append(gain)
    for light in lamps:
        color=np.asarray(light['color'])*light['energy']
        if light['position'] is None:
            ambient+=color/cfg['ambient']
        else:
            disk(light['position'],light['target'],light['diameter'],color/cfg['energy'])
    for azimuth,elevation,width in cfg['angles']:
        a,b=np.deg2rad([azimuth,elevation])
        point=np.array([0.,-.072,.021])
        xyz=point+cfg['radius']*np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)])
        disk(xyz.tolist(),point.tolist(),width,np.zeros(3))
    lights.append(dict(position=None,energy=cfg['ambient']))
    prior.append(ambient)
    for i,row in enumerate(lights):
        row['path']='%02d.exr'%i
    return lights,np.stack(prior)


def capture(parent,folder,settings=None):
    dest=folder/'lights'
    dest.mkdir(exist_ok=True,parents=True)
    specs=settings or read(ROOT/'configs/penumbra.json')
    lights=read(parent/'params.json')['light']['calibrated']
    table,prior=sample_layout(lights,specs)
    stamp=digest(parent/'portrait.blend')
    record=dict(lights=table,prior=prior,parent=parent.name,parent_sha=stamp,cfg=specs)
    if (dest/'layout.json').exists():
        prev=read(dest/'layout.json')
        if prev['parent_sha']!=stamp or prev['lights']!=table or any(
          prev['cfg'][k]!=specs[k] for k in ['probe_samples','resolution_pct','denoise_probes']):
            raise RuntimeError('Lighting input changed. Archive the obsolete probe directory.')
    else:
        write(dest/'layout.json',record)
    if (not (dest/'complete.json').exists() or any(not (dest/o['path']).exists() for o in table)
            or not (dest/'fixed.exr').exists()):
        blender('penumbra-probes','probe_penumbra',dest,file=parent/'portrait.blend',log=folder/'lights.log')
    return dest,table,prior


def validation(x,y,weight,focus,test,opt):
    """Spectral appearance and cast boundaries on held-out 9×9 blocks."""
    pixel=average(np.clip(abs(x-y),0.,.18).mean(2),weight*test)
    fine,mid,coarse=[blur((x-y)@LUMA,k) for k in opt['scales']]
    a,b=[average(abs(v),focus*test) for v in (fine-mid,mid-coarse)]
    contrast=a*opt['contrast_gain'][0]+b*opt['contrast_gain'][1]
    return dict(error=pixel+contrast,contrast=contrast,pixel=pixel,penumbra_fine=a,penumbra_coarse=b,
                validation=int(np.count_nonzero(test&(weight>.045))))


def solve(fields,fixed,observation,weight,focus,prior,exposure,opt):
    """IRLS on a fixed optical response plus nonnegative per-spectrum flux."""
    h,w,colors,n=fields.shape
    y,x=np.mgrid[:h,:w]
    held=(x//9+3*(y//9))%8==3
    valid=(weight>.045)&~held
    ids=np.flatnonzero(valid)
    rng=np.random.default_rng(862)
    if len(ids)>opt['budget']:
        ids=rng.choice(ids,opt['budget'],replace=False)
    if len(ids)<1000:
        raise ValueError('Insufficient unoccluded surface')
    def components(v):
        partial=[blur(v,r).reshape((-1,*v.shape[2:]))[ids] for r in opt['scales']]
        return [partial[0],partial[0]-partial[1],partial[1]-partial[2]]
    w0=weight.ravel()[ids]
    w1=focus.ravel()[ids]
    coverage=np.r_[w0,w1,w1]
    bands=opt['contrast_gain']
    def project(gains,gamma):
        value=fixed+np.einsum('hwci,ic->hwc',fields,gains.astype('f'))
        predicted=np.clip(srgb(value*2.**exposure),0.,1.)**(1./gamma)
        return validation(observation,predicted,weight,focus,held,opt)
    linear_fields=np.einsum('hwci,c->hwi',fields,LUMA)
    fixed_luma=fixed@LUMA
    # The sharp and broad gradient terms determine shadow location and degree of blur.
    # Restrict the solver to compact visible pixels. Avoid a matrix of whole image gradients.
    F=np.stack([np.stack(components(linear_fields[:,:,i]),0) for i in range(n)],axis=-1)
    del linear_fields
    selected=[]
    for gamma in opt['gamma']:
        ref=linear(observation**gamma)*(2.**-exposure)
        luminance=(ref@LUMA)
        brightness=1./np.sqrt(luminance.ravel()[ids]+.039)
        # Scale the shape of the local shadow before robust nonnegative fitting.
        mult=np.concatenate([brightness,brightness*np.sqrt(2.*bands[0]),brightness*np.sqrt(1.46*bands[1])])
        goal=np.concatenate(components(luminance-fixed_luma))
        eligible=np.asarray(opt.get('allowed',np.ones(n,bool)),bool)
        scale=np.zeros(n)
        inv=F.reshape(-1,n)[:,eligible]*mult[:,None]
        scale[eligible]=fit(inv,goal*mult,coverage,(prior@LUMA)[eligible],opt['penalty'],.044)
        use=scale>max(.001,.001*scale.max())
        if not use.any():
            raise ValueError('No physically possible illumination fit')
        gains=np.zeros_like(prior)
        enabled=np.flatnonzero(use)
        for c in range(3):
            response=np.stack([np.stack(components(fields[:,:,c,i])) for i in enabled],axis=-1)
            target=np.concatenate(components(ref[:,:,c]-fixed[:,:,c]))
            g=fit(response.reshape(-1,len(enabled))*mult[:,None],target*mult,coverage,scale[use],
                  opt['color_penalty'],.048)
            gains[use,c]=np.minimum(g,2.35*scale[use])
        # Spectrum constraint is applied via the penalty to avoid unphysical narrow-band sources.
        selected.append(dict(**project(gains,gamma),gamma=gamma,gains=gains,
                             sources=len(enabled),training=len(ids)))
    current=opt.get('baseline_gamma',opt['gamma'][0])
    reference=dict(**project(prior,current),gamma=current,gains=prior)
    best=min(selected,key=lambda s:s['error'])
    return dict(baseline=reference,best=best,tests=selected)


def evaluate_lamps(directory,layout,prior,cfg,view,opt):
    os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
    cv.setNumThreads(7)
    def load(name):
        im=cv.imread(str(directory/name),-1)
        if im is None or im.ndim!=3 or not np.isfinite(im).all():
            raise ValueError('Invalid radiance sample '+name)
        return np.maximum(im[:,:,:3][:,:,::-1],0.)
    fixed=load('fixed.exr')
    h,w=fixed.shape[:2]
    responses=np.empty((h,w,3,len(layout)),'f')
    for i,light in enumerate(layout):
        responses[:,:,:,i]=np.maximum(0.,load(light['path'])-fixed)
    def rescale(im):
        return cv.resize(im.astype('f'),(w,h),interpolation=cv.INTER_AREA)
    regions=sample_regions(view)
    skin=regions['skin']*1.+.83*regions['periocular']+.79*regions['lips']+.25*regions['hair']
    skin+=.70*regions['beard']+.34*regions['brows']+1.07*regions['eyes']+.13*regions['glasses']
    skin+=.36*regions['nose']+.52*regions['forehead']
    sharp=protected(view)
    nostrils=masks(view)['nostrils']
    nose=regions['nose']*1.
    focus=.18*skin+2.3*nose+7.4*sharp+.66*regions['periocular']+1.68*regions['lips']
    focus*=1.-inflate(regions['glasses'].astype('f'),5.)
    focus*=1.-inflate(nostrils,3.)
    obs=rescale(view['rgb'])/255.
    settings={**opt,'baseline_gamma':cfg['camera']['gamma']}
    results=solve(responses,fixed,obs,rescale(skin+1.66*sharp),rescale(focus),prior,
                  cfg['camera']['exposure'],settings)
    lights=[]
    for flux,lamp in zip(results['best']['gains'],layout):
        strength=max(flux)
        if strength>.0001:
            lights.append({**lamp,'energy':lamp['energy']*strength,'color':flux/strength})
    return lights,results


def proposal(parent,folder,cfg,view):
    """Estimate energy and colour of broad and narrow sources on actual lens and frame transport. Penalize false shadow edges."""
    specs=read(ROOT/'configs/penumbra.json')
    dest,layout,prior=capture(parent,folder,specs)
    lamps,results=evaluate_lamps(dest,layout,prior,cfg,view,specs)
    write(folder/'fit.json',results)
    cfg['light'].update(calibrated=lamps)
    cfg['camera'].update(gamma=results['best']['gamma'])
    cfg.update(quality=specs['samples'])
    return dict(probes=len(layout)+1,selected=lamps,validation=results['best'],original=results['baseline'],
         method='Within-photo holdout. Fixed cards, non-negative coloured area and environment lights.')


def criterion(parent,folder,before,after):
    stats=read(folder/'fit.json')
    a,b=stats['baseline'],stats['best']
    return b['error']<a['error'] and b['contrast']<a['contrast'],dict(
        held_out_contrast=[a['contrast'],b['contrast']],absolute_error=[a['error'],b['error']])
