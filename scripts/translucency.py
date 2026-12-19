"""Constrain the low-frequency chroma and oil partition of named tissues."""
import cv2 as cv
import numpy as np
from .common import CP,TEX,REPORT,ROOT,read
from .feedback import load_rgb
from .generate_textures import SIZE,pad,png,load_level
from .intrinsic import atlas_positions,exterior_mask,atlas_image,gray
from .mesh_audit import match_seams
from .regions import smooth,linear,blur
from .pigment import write_color,measure


def normalized(values,weight,width):
    w=weight.astype('f')
    return blur(values*w[:,:,None],width)/np.maximum(.001,blur(w,width)[:,:,None])


def tissue(pos,raw,coarse,lip,desired,exterior,opt):
    x,y,z=pos.T
    ax=abs(x)
    front=exterior*smooth((z-50.)/34.)
    width=np.exp(-(ax/26.5)**4)
    # Normalized logarithmic pigment is represented relative to the observed median.
    # Negative luminance is a true change in diffuse reflectance, not a shadow term.
    jaw=front*np.exp(-(ax/25.)**4-((y+49.)/17.6)**4)
    philtrum=front*width*np.exp(-((y+18.5)/10.8)**4)
    seam=front*np.exp(-(ax/28.3)**6-((y+28.4)/11.4)**6)
    orbit=front*np.exp(-((ax-31.)/26.)**6-((y-32.)/14.3)**4)
    alar=front*np.exp(-((ax-14.6)/9.)**4-((y-9.1)/14.2)**4)
    concentration=np.maximum.reduce([jaw*opt['jaw'],philtrum*opt['moustache'],seam*opt['corners'],
                      orbit*opt['orbit'],alar*opt['crease']])
    concentration+=lip*(opt['lip']-concentration)
    low=np.array([-.126,-.113,-.072],'f')
    tissue_low=low[None,:]*(.93*jaw+.98*philtrum+.74*seam+.63*orbit)[:,None]
    tissue_low+=orbit[:,None]*np.array([.016,-.034,-.057],'f')
    # The measured mean lip chroma, with a smaller contribution from the upper lip near the contact line.
    lip_tint=desired[None,:]+np.tanh((-y-27.5)/4.7)[:,None]*np.array([.06,.013,.02],'f')
    estimate=tissue_low+lip[:,None]*(lip_tint-tissue_low)
    detail=raw-coarse
    gain=np.clip(concentration,0.,1.)
    target=estimate+np.clip(detail,-.159,.159)*(.90-.28*lip[:,None])
    return raw+(target-raw)*gain[:,None],gain


def response(folder):
    valid,pos=atlas_positions()
    x,y,z=pos.T
    ax=abs(x)
    lip=gray(TEX/'lip.png')[valid]
    im=linear(load_rgb(folder/'albedo.png')[valid])
    def p95(values):
        return np.percentile(values,95)-np.percentile(values,5)
    d=np.log(.015+im.mean(1))
    chin=(ax<22.)&(abs(y+48.)<12.)&(z>91.)&(lip<.15)
    vermilion=(lip>.75)&(z>98.)&(ax<20.)
    ridge=(ax<18.)&(y<-13.)&(y>-19.5)&(z>100.)&(lip<.18)
    ranges=[p95(d[sel]) for sel in (chin,vermilion,ridge)]
    return dict(chin=ranges[0],lips=ranges[1],moustache=ranges[2],average=np.mean(ranges))


def proposal(parent,folder,cfg,view,override=None):
    """Separate diffuse vermilion from incident shadows and oily highlights. Rebalance the lips, chin, alar creases and orbital tissue."""
    cv.setNumThreads(7)
    opt=override or read(ROOT/'configs/style.json')['pigment']
    before=response(parent)
    valid,pos=atlas_positions()
    ext=exterior_mask(valid)
    x,y,z=pos.T
    ax=abs(x)
    median=np.array(read(REPORT/'skin.json')['median_linear_rgb'],'f')
    original=load_rgb(parent/'albedo.png')
    log=np.log(np.maximum(linear(original),.002)/median)
    del original
    base=log[valid]
    lip=gray(TEX/'lip.png')
    soft=blur(lip,6.51*SIZE/4096.)
    coverage=.71*soft[valid]+.29*lip[valid]
    # Avoid mixing the averaged lip and the neighbouring skin near the boundary.
    width=7.2*SIZE/4096.
    bright=normalized(log,lip*valid,width)[valid]
    skin=normalized(log,(1.-lip)*valid,width)[valid]
    coarse=skin+(bright-skin)*coverage[:,None]
    del bright,skin,log
    sample=(coverage>.8)&(z>100.)&(ax<19.)&(y<-18.)
    measured=np.median(base[sample],axis=0)
    neutral=np.mean(measured)
    muted=(measured-neutral)*opt['chroma']+neutral*opt['value']
    target,factor=tissue(pos,base,coarse,coverage,muted,ext,opt)
    seams=write_color(folder,valid,median*np.exp(target))
    png(folder/'regional_fit.png',atlas_image(valid,factor))
    del target,base,coarse
    # A separate low-contrast moist band near the lip contact line.
    wet=coverage*np.exp(-((y+27.2+.0044*x*x)/5.1)**2)
    jaw=smooth((z-74.)/20.)*np.exp(-((y+48.)/12.3)**4-(ax/24.)**4)
    _,_,q,u=load_level(0,1)
    for name,change,lo,hi in [('roughness',.035*jaw+.045*coverage-.09*wet,.319,.74),
                 ('specular',-.053*jaw-.042*coverage+.064*wet,.131,.46),
                 ('subsurface',.036*jaw+.080*coverage,.14,.55)]:
        path=folder/(name+'.png')
        field=gray(path)
        field[valid]=np.clip(field[valid]+change,lo,hi)
        png(path,match_seams(q,u,pad(field,valid,24),10.*SIZE/4096.))
    cfg.update(quality=opt['samples'])
    cfg['material'].update(opt['tissue'])
    return dict(before=before,after=response(folder),measured_lip=measured,lip_tint=muted,
                version=parent.name,settings=opt,seams=seams,albedo=measure(folder,view))


def criterion(parent,folder,before,after):
    data=read(folder/'changes.json')['updates']
    a,b=data['before']['average'],data['after']['average']
    return b<a*.86,dict(mouth_chin_log_range=[a,b])
