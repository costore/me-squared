"""Filter capture shadows on the registered high mesh before displacement baking."""
from pathlib import Path
import numpy as np
import cv2 as cv
import os,shutil
from .common import CP,ROOT,CONFIG,digest,read,write
from .final_bake import bake_displacements
from .reflectance import protected
from .generate_textures import png
from .regions import blur,smooth,inflate,masks
from .raster import sample
from .reconstruct_face import restore


def confidence(gray,cast,excluded,scale):
    """Attenuate long illumination edges but preserve weak local pore contrast."""
    v=blur(np.log(np.maximum(.045,gray)),2.15*scale)
    dx=cv.Sobel(v,cv.CV_32F,1,0,ksize=3,scale=scale/8.)
    dy=cv.Sobel(v,cv.CV_32F,0,1,ksize=3,scale=scale/8.)
    energy=blur(np.hypot(dx,dy),2.5*scale)
    reject=smooth((energy-.035)/.088)*.65
    broad=blur(inflate(excluded,6.*scale),3.45*scale)
    bands=blur(inflate(cast,3.25*scale),3.51*scale)
    quality=1.-np.maximum.reduce([reject,broad,bands])
    return np.clip(quality,0.,1.).astype('f')


def limited(h,w,limit):
    return w*limit*np.tanh(h/limit)


def tissue_filter(position,valid,strength):
    x,y,z=position.T
    ax=np.abs(x)
    front=smooth((z-58.)/29.)
    orbit=np.exp(-((ax-32.)/23.)**4-((y-34.)/16.)**4)*front
    ala=np.exp(-(ax/21.)**4-((y-4.)/19.)**4)*front
    lip=np.exp(-(ax/21.)**4-((y+28.)/8.)**4)*front
    face_gain=np.clip(strength-.283*orbit-.092*ala+.245*lip,.36,1.16)
    return face_gain*(.023+.977*valid)


def transfer(high,source,cfg,view,opt):
    """Re-use the exact subdivision order. Geometry changes only along the verified surface normal."""
    high.mkdir(exist_ok=True)
    info=read(source/'inspection.json')
    topology=read(source/'topology.json')
    if info['delta_sha']!=digest(high.parent/'delta.npy') or topology['delta_sha']!=info['delta_sha']:
        raise ValueError('The source displacement substrate belongs to a different cage')
    info.update(relief_parent=source.relative_to(CP).as_posix(),source=high.parent.name)
    write(high/'inspection.json',info)
    if not (high/'registered.npz').exists():
        try:
            os.link(source/'registered.npz',high/'registered.npz')
        except OSError:
            shutil.copyfile(source/'registered.npz',high/'registered.npz')
    with np.load(high/'registered.npz') as data:
        v,n,q,uv=(data[k] for k in ('v','n','q','uv'))
    with np.load(source/'height_sources.npz') as raw:
        before=raw['photo']
        synthetic=raw['procedural']
    pose=restore(CP/'03_relief')[0].cameras[0]
    xy=pose.project(v).astype('f')
    p=view['row']['face_width_px']/710.
    parts=masks(view)
    edges=protected(view)
    hardware=np.maximum.reduce([parts[k] for k in ('eyes','frame','nostrils','brow','scalp')])
    gray=cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY).astype('f')/255.
    weight=confidence(gray,edges,hardware,p)
    png(high/'relief_confidence.png',weight,16)
    factor=tissue_filter(v,sample(weight,xy),opt['photo_gain'])
    observed=limited(before,factor,opt['limit_mm'])
    mask=(abs(v[:,0])<23.)&(v[:,2]>98.)&(v[:,1]>-7.)&(v[:,1]<31.)
    suspect=mask & (sample(weight,xy)<.16)
    ref=abs(before)>.0003
    accepted=ref & (sample(weight,xy)>.90)
    def rms(x):
        return float(np.sqrt(np.mean(x*x))) if len(x) else 0.
    change=dict(bridge_rejected=int(suspect.sum()),bridge_photo_rms_mm=[rms(k[suspect]) for k in (before,observed)],
            accepted_vertices=int(accepted.sum()),trusted_rms_mm=[rms(k[accepted]) for k in (before,observed)],
            changed_positions=int((abs(before-observed)>1.e-5).sum()),settings=opt)
    write(high/'filter.json',change)
    bake_displacements(high,topology,info,v,n,q,uv,observed,synthetic,CONFIG['textures']['displacement_mm'])
    if topology['contact']['minimum_over_42mm']<0 or topology['non_neighbor_intersections']:
        raise ValueError('Displaced surface crosses a contact boundary')
    cfg['material']['bake_dir']=high.relative_to(CP).as_posix()
    return change


def proposal(parent,folder,cfg,view):
    """Remove high-contrast shadows from the physical relief and bake the corrected high surface to the edit cage."""
    cv.setNumThreads(7)
    opt=read(ROOT/'configs/detail.json')['relief']
    source=CP/cfg['material'].get('bake_dir','09_sculpt')
    result=transfer(folder/'high',source,cfg,view,opt)
    cfg.update(quality=opt['samples'])
    cfg['material'].update(opt['tissue'])
    return result


def criterion(parent,folder,before,after):
    data=read(folder/'high/filter.json')
    a,b=data['bridge_photo_rms_mm']
    c,d=data['trusted_rms_mm']
    ok=b<a*.3 and d>c*.54
    return ok,dict(unreliable_bridge_rms_mm=[a,b],retained_measured_rms_mm=[c,d])
