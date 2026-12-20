"""Preserve subject-specific features while repairing known lighting contamination."""
import cv2 as cv
import numpy as np
from .common import CP,ROOT,TEX,read,write
from .generate_textures import SIZE,pad,png,noise3
from .intrinsic import atlas_positions,exterior_mask,gray,atlas_image,harmonic_fill
from .feedback import load_rgb
from .raster import sample
from .final_bake import tissue_weights
from .regions import stroke,blur,smooth,srgb,linear


def remove_cast(image,valid,mask,scale):
    """Preserve the highest reliable local band while replacing shadow pigmentation."""
    area=np.where(mask>.001)
    if not len(area[0]):
        return image.copy()
    margin=round(90*scale)
    y,x=[slice(max(0,int(np.min(a))-margin),int(np.max(a))+1+margin) for a in area]
    part=image[y,x]
    amount=mask[y,x]
    keep=(amount<.05)*valid[y,x]
    base=blur(part,max(.8,2.7*scale))
    high=np.clip(part-base,-.053,.053)
    normalised=harmonic_fill(np.dstack([base,np.ones_like(amount)]),keep.astype('f'))
    target=normalised[:,:,:3]/np.maximum(.001,normalised[:,:,3:])
    out=image.copy()
    w=amount[:,:,None]
    out[y,x]=part*(1.-w)+(target+high*.62)*w
    return out


def shading_field(view):
    img=np.zeros(view['rgb'].shape[:2],'f')
    for item in view['ann'].get('cast_shadow_bands',[]):
        core=stroke(img.shape,item['polyline'],width=item['width'])
        band=smooth((blur(core,item['feather'])-.025)/.8)*item['strength']
        img=np.maximum(img,band)
    return img


def proposal(parent,folder,cfg,view):
    """Remove residual cast pigmentation and lens chroma. Calibrate pore relief and lip roughness."""
    settings=read(ROOT/'configs/polish.json')
    opt=settings['finish']
    valid,pos=atlas_positions()
    ext=exterior_mask(valid)
    a=load_rgb(parent/'albedo.png')
    base=linear(a)
    x,y,z=pos.T
    ax=abs(x)
    front=smooth((z-55)/34.)*ext
    with np.load(CP/'05_skin/projection.npz') as data:
        uv=data['xy']
        confidence=data['visibility']
    shadow=shading_field(view)
    mask=sample(shadow,uv)*front*smooth((confidence-.1)/.5)
    discard=atlas_image(valid,mask)
    png(folder/'illumination_mask.png',discard)
    restored=remove_cast(base,valid,discard*opt['exclusion_factor'],SIZE/4096.)
    tissue=restored[valid]
    del restored
    photo_median=np.array(read(CP.parent/'reports/skin.json')['median_linear_rgb'],'f')
    # Reduce chroma of lens reflections. Maintain the local luminance
    # structure except for highly specular outliers near the visible lid.
    eyelid=np.exp(-((ax-31.)/17.5)**4-((y-34.)/9.8)**4)*front
    shade=tissue.mean(1)/photo_median.mean()
    neutral=photo_median[None,:]*shade[:,None]*np.array([1.04,.948,.926],'f')
    mix=opt['lid_chroma']*eyelid
    tissue=tissue*(1.-mix[:,None])+neutral*mix[:,None]
    # Pigmentation of an observed full lip includes mild vertical striation.
    lip=gray(TEX/'lip.png')[valid]
    ridge=noise3(pos*np.array([1.,.12,.52],'f'),.276,893)
    highlight=noise3(pos,.184,529)
    vertical=lip*np.clip(.158*ridge+.051*highlight,-.19,.16)
    tissue*=1.+vertical[:,None]
    # Retain minute pigment variation in areas with lighting contamination.
    grain=noise3(pos,.37,798)
    tissue*=1.+((.040*grain+.067*highlight)*np.maximum(mask,.34))[:,None]
    factor=blur(atlas_image(valid,tissue),3.3*SIZE/4096.)[valid]
    tissue+=(factor-tissue)*(.17*eyelid[:,None])
    image=atlas_image(valid,srgb(np.clip(tissue,.003,.86)))
    png(folder/'albedo.png',pad(image,valid,24))
    pore,photo=tissue_weights(pos)
    # Mild contrast in the pore response follows measured oil distribution.
    pore=np.clip((pore/1.39+.15*grain+.092*ridge)*(1.-.31*eyelid),0.,1.)*ext
    png(folder/'pores.png',pad(atlas_image(valid,pore),valid,24))
    patch={}
    for key in ['roughness','specular']:
        arr=gray(parent/(key+'.png'))[valid]
        value=opt['lip_'+key]+highlight*.04+ridge*.03
        layer=arr*(1.-lip)+value*lip
        if key=='roughness':
            layer+=.028*eyelid
        png(folder/(key+'.png'),pad(atlas_image(valid,layer),valid,24))
    cfg['material'].update(pores=settings['microstructure'],
        normal=.86,micro=.84,roughness=.987,specular=1.09,subsurface=.94)
    cfg['eyes'].update(iris=.61,sclera=.163)
    cfg['groom'].update(brows_radius=.73,brows_length=.96,beard_radius=.681,beard_length=.91)
    cfg['glasses'].update(rim_roughness=.148,reflectance=.082)
    # Measure local UV contrast in the suspected occluder support.
    for key,im in [('before',a),('after',image)]:
        y0=cv.cvtColor(im,cv.COLOR_RGB2GRAY)
        band=np.abs(blur(y0,6.5)-blur(y0,39.))[valid]
        patch[key]=dict(mean_shadow_band=band[mask>.55].mean() if mask.max()>.55 else None,
                        mean_eye_band=band[eyelid>.6].mean())
    write(folder/'shadow.json',patch)
    return dict(surface=cfg['material'],shadow=patch,estimated_mask_area=int((mask>.45).sum()))


def criterion(parent,folder,before,after):
    band=read(folder/'shadow.json')
    a,b=band['before']['mean_shadow_band'],band['after']['mean_shadow_band']
    return (a is not None and b<a),band
