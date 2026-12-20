"""Inspect the intrinsic appearance in the registered camera independently of lighting."""
from pathlib import Path
import cv2 as cv
import numpy as np
from .common import ROOT,TEX,CP,REPORT,read,write,CONFIG
from .face_model import triangulate,loop_triangles
from .raster import rasterize,sample,interpolate
from .mesh_audit import seam_statistics
from .generate_textures import load_level,png
from .reconstruct_face import restore
from .feedback import load_rgb
from .regions import blur,smooth,srgb,linear


def screen_lookup(xy,z,q,uv,w,h,shape):
    _,idx,weights=rasterize(xy,triangulate(q),z,w,h,True)
    field=interpolate(uv.reshape(-1,2),loop_triangles(q),idx,weights)
    H,W=shape
    field*=[W,-H]
    field+=[-.5,H-.5]
    field[idx<0]=-1.
    return field


def band_filter(image,mask,width,strength):
    return image+(blur(image,width)-image)*(strength*mask[:,:,None])


def plates(folder):
    cam=restore(CP/'03_relief')[0].cameras[0]
    v,_,q,uv=load_level(0,1)
    v+=np.load(folder/'delta.npy')
    atlas=load_rgb(folder/'albedo.png')
    fields=screen_lookup(cam.project(v),cam.depth(v),q,uv,cam.w,cam.h,atlas.shape[:2])
    main=sample(atlas,fields)
    main[fields[:,:,0]<0]=0.
    png(folder/'pigment.png',main)
    stats=seam_statistics(q,uv,atlas)
    write(folder/'seams.json',stats)
    print(stats)


if __name__=='__main__':
    import sys
    plates(Path(sys.argv[1]))


def fix_pigment(parent,folder,cfg,view):
    """Suppress repeated inverse-rendering artefacts, match UV chart borders and re-tune optical reflections."""
    from .generate_textures import RAW,noise3,SIZE,pad
    from .intrinsic import atlas_positions,atlas_image,exterior_mask,gray
    from .mesh_audit import match_seams
    cv.setNumThreads(8)
    style=read(ROOT/'configs/polish.json')['pigment']
    valid,pos=atlas_positions()
    ext=exterior_mask(valid)
    x,y,z=pos.T
    dx=abs(x)
    front=smooth((z-49)/33)*ext
    eye=np.exp(-((dx-32.)/22.5)**4-((y-32.)/17.4)**4)*front
    brow=np.exp(-((dx-33.)/23.)**4-((y-52.)/8.1)**4)*front
    moustache=np.exp(-((dx-10.)/18.)**4-((y+17.)/12.)**4)*front
    chin=np.exp(-(dx/28.)**4-((y+56.)/16.)**4)*front
    beard=np.maximum(moustache,chin)
    nose=np.exp(-(x/20.)**4-((y-7.)/23.)**4)*front
    lip=gray(TEX/'lip.png')[valid]
    upper=smooth((y-62.)/23)*front
    cheeks=smooth((dx-26.)/17.)*front*smooth((26.-y)/18.)
    scale=SIZE/4096.
    a=load_rgb(parent/'albedo.png')
    # Projected luminance oscillations around the eyelids become amplified when
    # the camera response is optimized iteratively. Separate them from true folds.
    remove=np.clip(style['eyes']*eye+.55*beard+.54*brow+.23*upper+.13*cheeks+.25*nose,0.,.91)
    remove*=1.-.83*lip
    blurred=band_filter(a,atlas_image(valid,remove),5.6*scale,1.)
    tissue=linear(blurred[valid])
    median=np.array(read(REPORT/'skin.json')['median_linear_rgb'],'f')
    offset=np.log(np.maximum(.002,tissue)/median)
    luminance=offset.mean(1)
    tint=offset-luminance[:,None]
    # Reduce cast shadow and specular tint without replacing vermilion, dark
    # hair roots, freckles, or the region of the upper and lower lid margins.
    amount=np.minimum(.66,.23*eye+.26*beard+.245*brow+.21*upper+.24*nose+.17*cheeks)
    amount*=1.-.91*lip
    pigment=offset-amount[:,None]*(.89*luminance[:,None]+1.12*tint)
    fine=noise3(pos,.303,915)
    mid=noise3(pos,.824,299)
    pigment+=((.066*fine+.051*mid)*remove)[:,None]
    pigment+=(-.115*lip-.052*brow-.061*beard-.041*eye)[:,None]
    # Pigmentation in the moustache is partially inferred from nearby measured skin.
    pigment+=moustache[:,None]*(1.-lip[:,None])*np.array([.004,.051,.074],'f')
    clean=srgb(np.clip(median*np.exp(pigment),.002,.852))
    field=atlas_image(valid,clean)
    field=pad(field,valid,24)
    _,_,q,uv=load_level(0,1)
    before=seam_statistics(q,uv,a)
    field=match_seams(q,uv,field,style['stitch_px']*scale)
    png(folder/'albedo.png',field)
    after=seam_statistics(q,uv,load_rgb(folder/'albedo.png'))
    def ripple(img):
        contrast=np.abs(img-blur(img,4.5*scale)).mean(2)[valid]
        return np.mean(contrast[eye>.56])*255.
    report=dict(seams_before=before,seams_after=after,eyelid_before=ripple(a),eyelid_after=ripple(field))
    write(folder/'appearance.json',report)
    cfg['material'].update(style['material'])
    cfg['eyes'].update(style['eye_shader'])
    cfg['light']['show_lamps']=True
    cfg['glasses'].update(reflectance=.053,rim_roughness=.118)
    cfg['groom'].update(style['groom'])
    return dict(diagnostics=report,surface=cfg['material'],ocular=cfg['eyes'],groom=cfg['groom'])


def criterion(parent,folder,before,after):
    report=read(folder/'appearance.json')
    return (report['seams_after']['mean_abs_rgb_255']<1.
            and report['eyelid_after']<report['eyelid_before']*.7),report
