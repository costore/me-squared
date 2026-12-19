"""Surface-space continuity tests and multiband pigment correction across grazing views."""
import numpy as np
import cv2 as cv
from .regions import blur,linear,smooth
from .common import read,write,REPORT,TEX,ROOT
from .generate_textures import noise3,png,SIZE
from .intrinsic import atlas_positions,atlas_image,exterior_mask,gray
from .feedback import load_rgb
from .pigment import write_color,measure


def relax(log,low,target,weight,rate,limit,texture):
    detail=log-low
    # The low band on the outside of the mask is allowed to vary slowly.
    broad=target+limit*np.tanh((low-target)/limit)*(1.-rate)
    revised=broad+detail*np.asarray(texture)[...,None]
    return log+np.clip(weight,0.,1.)[...,None]*(revised-log)


def regional(xyz,exterior):
    x,y,z=xyz.T
    ax=abs(x)
    front=exterior*smooth((z-30.)/30.)
    temple=smooth((ax-25.)/31.)*smooth((z-49.)/23.)*smooth((102.-y)/22.)*smooth((y-21.)/34.)
    cheek=smooth((ax-30.)/26.)*smooth((y+72.)/23.)*smooth((43.-y)/27.)
    chin=np.exp(-(ax/31.)**4-((y+68.)/9.6)**4)*smooth((z-55.)/29.)
    ala=smooth((z-89.)/15.)*np.exp(-(ax/21.)**4-((y-10.)/15.)**4)
    return front*np.maximum.reduce([cheek,temple*.822,chin*.951,ala*.722])


def edge_risk(log,region,scale):
    """Measure midscale gradients on the valid, lateral dermis only, excluding the hairline."""
    y=np.mean(log,axis=-1)
    filtered=blur(y,4.7*scale)
    dx=cv.Sobel(filtered,cv.CV_32F,1,0,ksize=3,scale=scale/8.)
    dy=cv.Sobel(filtered,cv.CV_32F,0,1,ksize=3,scale=scale/8.)
    g=np.hypot(dx,dy)[region]
    if len(g)<20:
        raise ValueError('Not enough exposed surface for a continuity test')
    return dict(rms=np.sqrt(np.mean(g*g)),p999=np.percentile(g,99.9),samples=g.size)


def proposal(parent,folder,cfg,view):
    """Even the low-frequency skin transition at grazing incidences and taper the inferred colour across cheeks, forehead, alae and lower jaw."""
    cv.setNumThreads(7)
    opt=read(ROOT/'configs/detail.json')['lateral']
    scale=SIZE/4096.
    valid,p=atlas_positions()
    x,y,z=p.T
    ax=abs(x)
    ext=exterior_mask(valid)
    amount=regional(p,ext)
    area=(z>54.)&(z<88.)&(y<17.)&(y>-39.)&(ax>50.)&ext
    region=atlas_image(valid,area)>.5
    png(folder/'transition.png',atlas_image(valid,amount))
    median=np.array(read(REPORT/'skin.json')['median_linear_rgb'],'f')
    pixels=load_rgb(parent/'albedo.png')
    log=np.log(np.maximum(.003,linear(pixels))/median)
    del pixels
    initial=edge_risk(log,region,scale)
    # A little over half a millimetre at this atlas scale. Preserve the real
    # blemishes and compensate only for the broad exposure field.
    low=blur(log,scale*opt['separate'])[valid]
    signal=log[valid]
    del log
    cheek_zone=smooth((ax-35.)/12.)*smooth((42.-y)/22.)*smooth((y+57.)/23.)
    jaw=smooth((-43.-y)/16.)*smooth((z-46.)/29.)
    alae=np.exp(-(ax/18.)**4-((y-12.)/18.)**4)
    irregular=noise3(p,3.84,2542)*.062+noise3(p,1.37,1989)*.042
    capillary=noise3(p,4.26,5146)*.052+noise3(p,1.05,587)*.032
    target=np.zeros_like(low)
    target+=irregular[:,None]+capillary[:,None]*np.array([.85,-.41,-1.33],'f')
    target+=jaw[:,None]*np.array([-.154,-.129,-.079],'f')
    target+=cheek_zone[:,None]*np.array([.042,.008,-.006],'f')
    target+=alae[:,None]*np.array([.076,.011,-.023],'f')
    contrast=1.-.425*alae-.16*jaw
    adjusted=relax(signal,low,target,amount,opt['rate'],opt['limit'],contrast)
    del target,low,signal
    seams=write_color(folder,valid,np.minimum(.85,median*np.exp(adjusted)))
    del adjusted
    actual=np.log(np.maximum(.003,linear(load_rgb(folder/'albedo.png')))/median)
    final=edge_risk(actual,region,scale)
    del actual
    cfg.update(quality=opt['samples'])
    return dict(pre=initial,post=final,seams=seams,settings=opt,pigment=measure(folder,view),
           attribution='Fine captured pigment over a slow blend into the local measured skin median. Added capillary variation is procedural.')


def criterion(parent,folder,before,after):
    stats=read(folder/'changes.json')['updates']
    a,b=stats['pre'],stats['post']
    score=1.-b['p999']/a['p999']
    return score>.14 and b['rms']<a['rms'],dict(gradient_p999_reduction=score)


def connect(log,mask,scale,opt):
    """Transport broad local tone across the transition. Exclude compact dark pigment."""
    narrow=blur(log,max(.68,scale*opt['fine']))
    local=np.mean(log-narrow,axis=2)
    confidence=1.-smooth((-local-.061)/opt['falloff'])
    # Very small spots share a fixed neighborhood. Avoid creating a halo around them.
    confidence=np.minimum(confidence,1.-blur(1.-confidence,max(.7,scale*3.67)))
    coarse=blur(log,opt['wide']*scale)
    # Correct only the middle band. Dampen variation above the reliable texture passband.
    delta=coarse-narrow
    delta+=.31*(narrow-blur(log,2.3*scale))
    correction=opt['limit']*np.tanh(delta/opt['limit'])
    return correction*(mask*opt['rate']*confidence)[...,None],confidence


def coherent(parent,folder,cfg,view):
    """Blend a measured low band into the lateral cheeks while guarding localized dark spots, fine skin texture and jaw stubble."""
    cv.setNumThreads(7)
    o=read(ROOT/'configs/detail.json')['connect']
    scale=SIZE/4096.
    valid,p=atlas_positions()
    ext=exterior_mask(valid)
    x,y,z=p.T
    k=abs(x)
    lateral=smooth((k-31.)/21.)*smooth((z-41.)/23.)*smooth((98.-z)/14.)
    cheek=smooth((33.-y)/15.)*smooth((y+57.)/21.)
    temples=smooth((y-35.)/28.)*smooth((104.-y)/18.)*smooth((z-57.)/15.)
    jaw=np.exp(-((y+69.)/9.4)**4-(k/27.)**6)*smooth((z-64.)/26.)
    zone=atlas_image(valid,ext*np.maximum(lateral*(cheek+.8*temples),.77*jaw))
    png(folder/'transition.png',zone)
    area=(z>54.)&(z<88.)&(y<17.)&(y>-39.)&(k>50.)&ext
    selected=atlas_image(valid,area)>.5
    median=np.asarray(read(REPORT/'skin.json')['median_linear_rgb'],'f')
    log=np.log(np.maximum(.003,linear(load_rgb(parent/'albedo.png')))/median)
    initial=edge_risk(log,selected,scale)
    delta,mask=connect(log,zone,scale,o)
    correction=delta[valid]
    del delta
    png(folder/'protected_marks.png',1.-mask)
    preserve=(mask[valid]<.25)&(k>43.)&(k<63.)&(z>79.)&ext&(y<14.)&(y>-29.)
    signal=log[valid]
    del log
    # Roll off the tint below the beard where the shirt may have influenced the chroma.
    final=signal+correction
    extra=(.64*jaw*ext)[:,None]
    final-=extra*np.maximum(0.,final+.097)
    retained=float(np.percentile(abs(final[preserve]-signal[preserve]),95)) if preserve.any() else None
    seams=write_color(folder,valid,np.minimum(.85,median*np.exp(final)))
    del signal,correction,final
    actual=np.log(np.maximum(.003,linear(load_rgb(folder/'albedo.png')))/median)
    after=edge_risk(actual,selected,scale)
    cfg.update(quality=o['samples'])
    return dict(pre=initial,post=after,protected=int(preserve.sum()),log_error_p95=retained,
               seams=seams,settings=o,pigment=measure(folder,view))
