"""Reproduce lip contrast using independent chroma, skin folds and the wet surface layer."""
import cv2 as cv
import numpy as np
from .common import ROOT,TEX,REPORT,read,write
from .generate_textures import SIZE,png,noise3,load_level,pad
from .intrinsic import atlas_positions,atlas_image,gray,exterior_mask
from .regions import masks,linear,smooth,blur
from .feedback import load_rgb
from .raster import sample
from .local_fit import project
from .dermal_solver import shared_indices
from .mesh_audit import match_seams
from .pigment import write_color,measure


def residual(target,matched,area,px,gamma):
    """Transfer real striation contrast, without treating the dark lip contact line as pigmentation."""
    log=np.log((linear(np.power(target,gamma))+.018)/(linear(np.power(matched,gamma))+.018))
    log=.55*np.tanh(log/.55)
    # Treat shadows and colour on different length scales. The high band aligned
    # with the lip tangent is more sensitive to contact than the normal band.
    broad=blur(log,8.01*px)
    middle=blur(log,2.43*px)
    narrow=blur(log,.67*px)
    strands=cv.GaussianBlur(log,(0,0),.54*px,sigmaY=2.1*px)
    extra=cv.GaussianBlur(strands,(0,0),1.96*px,sigmaY=.51*px)
    striae=.72*(strands-extra)+.21*(narrow-middle)
    response=.71*broad+.48*(middle-broad)+striae
    lum=response.mean(2,keepdims=True)
    tint=response-lum
    response=.39*np.tanh(lum/.443)+.193*np.tanh(tint/.172)
    return .525*np.tanh(response/.525)*np.clip(blur(area,3.21*px)*1.1,0.,1.)[...,None]


def tissue(pos,lip,ridge):
    x,y,z=pos.T
    lower=smooth((-y-27.)/4.7)
    near=np.exp(-((y+27.+.0043*x*x)/4.8)**2)
    return dict(roughness=lip*(.071+.034*near+.012*lower+.054*ridge),
             specular=-lip*(.047+.044*near+.012*lower+.028*ridge),
             subsurface=-lip*(.043+.029*near),pores=-.024*lip)


def proposal(parent,folder,cfg,view):
    """Restore measured lip striation and value contrast. Reduce two broad white glints by fitting tissue roughness and wetness separately."""
    cv.setNumThreads(6)
    opt=read(ROOT/'configs/optical.json')['lip']
    valid,p=atlas_positions()
    lip=gray(TEX/'lip.png')
    soft=blur(lip,SIZE/4096.*4.67)
    coverage=soft[valid]
    x,y,z=p.T
    front=exterior_mask(valid)*smooth((z-76.)/13.)
    # Visible lip surfaces curve sharply along the recess. Avoid extrapolating
    # the contact shadow or any active changes to teeth and gums.
    weight=front*smooth((28.-abs(x))/5.)*smooth((y+45.)/9.)*smooth((-12.-y)/6.)
    sel=weight>.001
    active=coverage[sel]*weight[sel]
    coord=p[sel]
    u,v,w=coord.T
    wavy=u+.29*np.sin(v*.99+u*.63)+.155*np.sin(v*1.7+u*.11)-.11*(v+27.)*np.tanh(u/10.)
    local=np.column_stack((wavy,v*.126,w*.21)).astype('f')
    fine=noise3(local,.225,13291)
    coarser=noise3(local,.48,13890)
    ridge=np.tanh(.81*fine+1.07*coarser)
    field=tissue(coord,active,ridge)
    _,_,q,uv=load_level(0,1)
    summaries={}
    for name,shift in field.items():
        f=folder/(name+'.png')
        values=gray(f if f.exists() else TEX/(name+'.png'))
        a=values[valid]
        region=active>.45
        before=np.median(a[sel][region])
        a[sel]=np.clip(a[sel]+shift,.061 if name!='pores' else 0.,.86)
        summaries[name]=[before,np.median(a[sel][region])]
        values[valid]=a
        png(f,match_seams(q,uv,pad(values,valid,24),10.*SIZE/4096.))
    photo=view['rgb'].astype('f')/255.
    old=load_rgb(parent/'matched.png',photo.shape[1::-1])
    px=view['row']['face_width_px']/710.
    observed=masks(view)['lip']
    delta=residual(photo,old,observed,px,cfg['camera']['gamma'])
    png(folder/'lip_residual.png',.5+.91*delta)
    with np.load(project(folder)) as mapping:
        keep,ids=shared_indices(valid,mapping['index'])
        samples=mapping['screen'][keep]
        trust=mapping['trust'][keep]
    amount=np.clip(coverage[ids]*1.41,0.,1.)*weight[ids]*smooth(trust/.41)
    adjustment=sample(delta,samples)*amount[:,None]
    color=linear(load_rgb(parent/'albedo.png')[valid])
    color[ids]*=np.exp(adjustment*opt['gain'])
    color[sel]*=np.exp((active*ridge*opt['simulated_detail'])[:,None])
    png(folder/'simulated_striae.png',atlas_image(valid,expand(sel,ridge*active))*.5+.5)
    seams=write_color(folder,valid,color)
    cfg.update(quality=opt['samples'])
    return dict(estimated=summaries,seams=seams,skin=measure(folder,view),settings=opt,
          lip_active=int((active>.3).sum()),source='Directional local photo residual in lip_residual.png. Procedural striae are recorded separately.')


def expand(sel,samples):
    ans=np.zeros(len(sel),'f')
    ans[sel]=samples
    return ans


def criterion(parent,folder,before,after):
    a,b=before['regions']['lips'],after['regions']['lips']
    return b['delta_e76']<a['delta_e76'] or b['ssim']>a['ssim'],dict(
        color=[a['delta_e76'],b['delta_e76']],structure=[a['ssim'],b['ssim']],
        contrast=[a['contrast_photo'],a['contrast_render'],b['contrast_render']])
