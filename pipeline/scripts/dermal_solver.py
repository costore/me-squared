"""Diffuse material fitting with smooth continuation under glasses and cast shadows."""
import cv2 as cv
import numpy as np
from .common import ROOT,TEX,CP,REPORT,read,write
from .regions import blur,inflate,linear,masks,smooth,srgb
from .intrinsic import gray,harmonic_fill,atlas_positions,atlas_image,exterior_mask
from .generate_textures import RAW,SIZE,pad,png,noise3,load_level
from .mesh_audit import match_seams,seam_statistics
from .reflectance import protected,reprojection,leakage
from .feedback import WORK,load_rgb
from .raster import sample


def continuation(field,trust,scale):
    """Reconstruct a differentiable pigment transition without bleeding dark tint through the boundary."""
    keep=np.clip(trust,0.,1.).astype('f')
    value=field.astype('f')
    # Extend with a pyramid, then relax near the finest boundary.
    filled=harmonic_fill(value,keep)
    dist=cv.distanceTransform((keep>.54).astype('uint8'),cv.DIST_L2,5)
    gradient=smooth((dist-1.*scale)/(8.*scale))
    if value.ndim==3:
        gradient=gradient[:,:,None]
        keep=keep[:,:,None]
    for sigma in [7.5, 4.5, 2.5, 1.35]:
        for _ in range(5):
            filled=blur(filled,sigma*scale)*(1.-keep)+keep*value
    smooth_field=blur(filled,3.15*scale)
    return smooth_field+(filled-smooth_field)*gradient


def reduce_exposure(offset,gain,color_gain,clamp):
    lum=offset.mean(axis=-1)
    chroma=offset-lum[...,None]
    hue=chroma*(color_gain*(.57+.43*gain))[...,None]
    return (gain*clamp*np.tanh(lum/clamp))[...,None]+hue


def external_fields(view,now,neutral,valid):
    px=view['row']['face_width_px']/710.
    ms=masks(view)
    cast=protected(view)
    excl=np.maximum.reduce([inflate(ms['frame'],5.*px),inflate(ms['eyes'],8.*px),
            inflate(ms['nostrils'],7.*px),ms['scalp'],inflate(ms['brow'],1.5*px)])
    trust=valid*ms['skin']*(1.-excl)*(1.-cast)*(1.-ms['lip'])
    block=1.-smooth((trust-.22)/.75)
    # Broaden the mask beyond the lens frame and the ends of a cast shadow.
    block=inflate(block,6.3*px)
    support=1.-blur(block,2.1*px)
    offset=np.log((linear(now)+.004)/(linear(neutral)+.004))
    completed=continuation(offset,support,px)
    middle=blur(completed,2.35*px)
    broad=blur(completed,11.1*px)
    return offset,completed,middle,broad,support


def evidence_fields(parent,view):
    a,valid=reprojection(parent)
    b,visible=reprojection(WORK/'p15_intrinsics')
    d,field,mid,low,trust=external_fields(view,a,b,valid&visible)
    return d,field,mid,low,trust,leakage(a,valid,view)


def exposure_maps(folder,valid,q,uv,region,cfg,options):
    normal=options['tissue']
    cfg['material'].update(normal)
    for name,increment,lo,hi in [('roughness',options['rough_bias'],.282,.74),
                                ('specular',-options['spec_reduce'],.107,.48)]:
        source=folder/(name+'.png')
        field=gray(source if source.exists() else TEX/(name+'.png'))
        adjusted=np.clip(field[valid]+region*increment,lo,hi)
        field[valid]=adjusted
        png(folder/(name+'.png'),match_seams(q,uv,pad(field,valid,24),9.75*SIZE/4096.))


def shared_indices(valid,index):
    """The two subdivision levels can differ by a few texels at island boundaries."""
    within=valid.ravel()[index]
    return within,np.cumsum(valid.ravel(),dtype='i')[index[within]]-1


def proposal(parent,folder,cfg,view,override=None):
    """Extend reliable log reflectance across hidden areas. Decouple lip pigment, highlights, beard, eyelids and cast shadows."""
    from .local_fit import project
    cv.setNumThreads(8)
    options=override or read(ROOT/'configs/restoration.json')['continuation']
    original,extended,mid,broad,support,previous=evidence_fields(parent,view)
    png(folder/'trusted_observations.png',support)
    png(folder/'continuous_log_gain.png',.5+mid*.53)
    png(folder/'residual_before.png',.5+original*.53)
    path=project(folder)
    with np.load(path) as mapping:
        idx,pixels,weight=(mapping[k] for k in ('index','screen','trust'))
    valid,pos=atlas_positions()
    within,keep=shared_indices(valid,idx)
    pixels,weight=pixels[within],weight[within]
    x,y,z=pos.T
    k=abs(x)
    front=smooth((z-36.)/42.)*smooth((y+85.)/19.)*exterior_mask(valid)
    center=front*smooth((z-68)/24.)
    brow=np.exp(-((k-29.)/26.)**6-((y-51.)/10.)**4)*front
    eyes=np.exp(-((k-32.)/23.5)**6-((y-33.)/17.6)**4)*front
    lip=gray(TEX/'lip.png')[valid]
    nose=np.exp(-(k/21.)**4-((y-8.)/26.)**4)*center
    moustache=np.exp(-(k/34.)**6-((y+23.)/13.)**2)*center
    jaw=np.exp(-(k/32.)**6-((y+55.)/16.)**4)*front
    forehead=np.exp(-(k/47.)**4-((y-83.)/26.)**4)*front
    base=load_rgb(WORK/'p15_intrinsics/albedo.png')
    observed=load_rgb(parent/'albedo.png')
    log_base=np.log(np.maximum(.003,linear(base[valid])))
    log_current=np.log(np.maximum(.003,linear(observed[valid])))
    delta=log_current-log_base
    applied=delta.copy()
    low=sample(broad,pixels)
    medium=sample(mid,pixels)
    completed=sample(extended,pixels)
    narrow=completed-medium
    show=np.clip(options['gain']+options['forehead']*forehead+options['nose']*nose
                   -options['eyes']*eyes-options['brow']*brow-options['jaw']*jaw-
                   options['muzzle']*moustache,.12,1.05)
    signal=options['broad']*low+options['middle']*(medium-low)+options['detail']*narrow
    correction=reduce_exposure(signal,show[keep],options['chroma'],options['limit'])
    contribution=smooth(weight/.45)*(1.-lip[keep])
    applied[keep]+=contribution[:,None]*(correction-delta[keep])
    # Preserve shaft-scale texture from the neutral estimate and fit lip colour
    # inside the measured contour while limiting the bright line above the mouth.
    target=log_base+applied
    median=np.array(read(REPORT/'skin.json')['median_linear_rgb'],'f')
    tint=target-np.log(median)
    curb=np.clip(moustache*(1.-lip)*options['upper']+.19*nose+.21*eyes,0.,1.)
    pigment=np.array([-.099,-.11,-.092],'f')
    blend=np.minimum(.94,curb*1.12)
    ridge=tint-np.log(np.maximum(.003,linear(blur(base,3.2)[valid]))/median)
    target-=blend[:,None]*(tint-pigment-np.clip(ridge,-.083,.083)*.35)
    mouth=np.clip(options['lips']*lip,0.,1.)
    # A source-driven vermilion estimate is retained. Soften the contact ink that
    # can otherwise appear when the opposed lip surfaces are seen from the side.
    target+=mouth[:,None]*(log_base-target)
    target+=mouth[:,None]*np.array([-.018,.091,.098],'f')
    # The optical calibration should not trigger additional UV detail outside the face.
    estimated=np.clip((1.-.5*show)*(.28*moustache+.24*eyes+.18*jaw+.12*nose),0.,.41)
    target+=(estimated*(noise3(pos,.34,919)*.171+noise3(pos,.132,952)*.133))[:,None]
    del original,extended,mid,broad,base,observed,log_base,log_current,delta,applied
    field=atlas_image(valid,srgb(np.clip(np.exp(target),.002,.84)))
    _,_,q,u=load_level(0,1)
    field=match_seams(q,u,pad(field,valid,24),10.*SIZE/4096.)
    png(folder/'albedo.png',field)
    png(folder/'latent_weight.png',atlas_image(valid,show))
    report=seam_statistics(q,u,field)
    del field
    exposure_maps(folder,valid,q,u,np.clip(.89*forehead+.76*eyes+.44*brow+.13*nose,0.,1.),cfg,options)
    cfg['material']['pores'].update(options['pores'])
    result,visible=reprojection(folder,True)
    now=leakage(result,visible,view)
    return dict(settings=options,seams=report,prior=previous,actual=now,
        overlap=len(keep),excluded_uv_border=len(idx)-len(keep),
        protection='Gaps under rims and beyond observed facial occlusions use smooth continuation.')


def criterion(parent,folder,before,after):
    stats=read(folder/'changes.json')['updates']
    a=stats['prior']
    b=stats['actual']
    return b['broad_p95']<.97*a['broad_p95'],dict(log_residual_p95=[a['broad_p95'],b['broad_p95']])
