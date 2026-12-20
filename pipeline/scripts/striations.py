"""Infer only coherent, resolved lip striae. The metric height is a bounded prior."""
import os,shutil
import cv2 as cv
import numpy as np
from .regions import smooth,blur,masks
from .raster import sample
from .common import ROOT,CP,CONFIG,read,write,digest
from .feedback import load_rgb


def transversal(img,px):
    """Odd/even detail transverse to near-vertical striae, normalised to the native photo."""
    img=np.ascontiguousarray(img,dtype='f')
    first=cv.GaussianBlur(img,(0,0),max(.37,.524*px),sigmaY=max(1.,1.56*px))
    return first-cv.GaussianBlur(first,(0,0),max(.91,1.89*px),sigmaY=.26*px)


def isolate(area,seam,px):
    inside=cv.distanceTransform(np.uint8(area>.5),cv.DIST_L2,cv.DIST_MASK_PRECISE)
    y=np.arange(area.shape[0],dtype='f')[:,None]
    return area*smooth((inside/px-1.25)/4.84)*smooth((abs(y-seam[None,:])/px-4.4)/4.71)


def evidence(image,area,seam,px):
    # Common-mode attenuation acts on all channels. Use the local gradient tensor
    # as a veto on horizontal bands, JPEG ringing at the seam, and isolated specks.
    level=np.log(np.maximum(np.asarray(image,dtype='f'),.035)+.065)
    mono=level@np.array([.46,.37,.17],'f')
    g=blur(mono,.57*px)-blur(mono,1.78*px)
    x=cv.Sobel(g,cv.CV_32F,1,0,scale=px/8.)
    y=cv.Sobel(g,cv.CV_32F,0,1,scale=px/8.)
    a=blur(x*x,2.19*px)
    b=blur(y*y,2.19*px)
    c=blur(x*y,2.19*px)
    direction=smooth((a/(a+b+.000023)-.416)/.35)
    coherence=smooth((np.hypot(a-b,2.*c)/(a+b+.000022)-.25)/.51)
    detail=transversal(level,px)
    band=detail@np.array([.46,.37,.17],'f')
    # Reject strong changes in chromaticity even if apparent luminance also changes.
    power=blur(band*band,2.24*px)
    channel_energy=blur(np.mean(detail**2,axis=2),2.24*px)
    grey=smooth((power/(channel_energy+.000042)-.20)/.48)
    weight=direction*coherence*grey*isolate(area,seam,px)
    result=(band-blur(band,4.65*px))*weight
    return np.asarray(result,dtype='f'),np.asarray(weight,dtype='f')


def lift(v,cosine,xy,field,maximum,radius):
    """Separate apparent shade from a bounded depth prior. Displace in millimeters."""
    anterior=smooth((v[:,2]-76.)/14.)*smooth((cosine-.18)/.575)
    return anterior*maximum*np.tanh(sample(field,xy)/radius)


def assess(target,images,area,seam,px):
    weight=isolate(area,seam,px)
    def fine(x):
        return transversal(x@np.array([.29,.56,.15],'f'),px)
    def rms(f):
        return np.sqrt(np.average(f*f,weights=weight))
    ref=fine(target)
    result=[]
    for im in images:
        band=fine(im)
        amp=rms(band)
        result.append(dict(rms=rms(ref-band),amplitude=amp,target=rms(ref),
                           correlation=np.average(band*ref,weights=weight)/max(1.e-9,rms(ref)*amp)))
    return result


def local_images(view,folders):
    from .lip_contour import contour
    px=view['row']['face_width_px']/710.
    full=masks(view)['lip'].astype('f')
    cy,cx=np.nonzero(full>.45)
    y0,x0=np.maximum([cy.min(),cx.min()]-np.round(px*19).astype(int),0)
    y1,x1=np.array([cy.max(),cx.max()])+int(round(px*19))+1
    rect=np.s_[y0:y1,x0:x1]
    area=full[rect]
    x,y=contour(view)
    seam=np.interp(x0+np.arange(area.shape[1]),x,y).astype('f')-y0
    photo=view['rgb'][rect].astype('f')/255.
    images=[load_rgb(p/'matched.png',view['rgb'].shape[1::-1])[rect] for p in folders]
    return (x0,y0),photo,images,area,seam,px


def visibility(xy,z,q,size,px):
    from .face_model import triangulate
    from .raster import rasterize
    zoom=max(1,min(3,int(round(2./px))))
    h,w=size
    pts=xy*zoom
    front=rasterize(pts,triangulate(q),z,w*zoom,h*zoom,True)[0]
    return smooth((.48-abs(sample(front,pts)-z))/.327).astype('f')


def reconstruct(parent,folder,src,view,config):
    from .reconstruct_face import restore
    location,photo,images,area,seam,px=local_images(view,[parent])
    offset,weight=evidence(photo,area,seam,px)
    cv.imwrite(str(folder/'direction_support.png'),np.uint8(np.clip(
               np.vstack([photo,np.dstack([.5+6.*offset,weight,.5-6.*offset])])[:,:,::-1]*255.,0.,255.)))
    high=folder/'sculpt'
    high.mkdir(exist_ok=True)
    inspection=read(src/'inspection.json')
    topology=read(src/'topology.json')
    if inspection['delta_sha']!=topology['delta_sha'] or topology['delta_sha']!=digest(folder/'delta.npy'):
        raise ValueError('Lip relief and displaced geometry are on different meshes')
    inspection.update(source=folder.name,relief_parent=src.relative_to(CP).as_posix())
    write(high/'inspection.json',inspection)
    reg=high/'registered.npz'
    if not reg.is_file():
        try:
            os.link(src/reg.name,reg)
        except OSError:
            shutil.copyfile(src/reg.name,reg)
    if digest(reg)!=digest(src/reg.name):
        raise ValueError('Cannot apply striation field to an unrelated mesh')
    with np.load(reg) as data:
        v,n,q,uv=(data[k] for k in ('v','n','q','uv'))
    with np.load(src/'height_sources.npz') as data:
        observed,generated=data['photo'],data['procedural']
    subset=(abs(v[:,0])<35.)&(np.abs(v[:,1]+27.)<24.)&(v[:,2]>76.)
    ids=np.flatnonzero(subset)
    index=np.full(len(v),-1,'i')
    index[ids]=np.arange(len(ids))
    faces=index[q]
    faces=faces[np.all(faces>=0,axis=1)]
    part=v[ids]
    camera=restore(CP/'03_relief')[0].cameras[0]
    xy=(camera.project(part)-location).astype('f')
    cosine=camera.origin-part
    cosine=(n[ids]*cosine).sum(1)/np.linalg.norm(cosine,axis=1)
    seen=visibility(xy,camera.depth(part),faces,area.shape,px)
    update=lift(part,cosine,xy,offset,config['limit_mm'],config['soft_clip'])*seen
    trust=sample(weight,xy)*smooth((cosine-.18)/.575)*seen
    active=trust>.14
    previous=observed[ids].copy()
    # Replace unstructured photo relief only on the strongest coherent bands.
    observed[ids]=previous*(1.-trust*config['replace'])+update
    generated[ids]*=1.-config['procedural_reduction']*trust
    def rms(y):
        return float(np.sqrt(np.mean(y*y))) if len(y) else 0.
    stats=dict(pixel_support=int((weight>.1).sum()),vertices=int(active.sum()),
               touched=int((abs(observed[ids]-previous)>.00002).sum()),settings=config,
               min_mm=update.min(),max_mm=update.max(),
               existing_mm=rms(previous[active]),estimated_mm=rms(update[active]),
               new_mm=rms(observed[ids][active]),procedural_mm=rms(generated[ids][active]),
               photo_bands=assess(photo,images,area,seam,px)[0],
               evidence='Single photo contrast and orientation. Heights and the darkness-to-depth sign are priors.')
    np.savez(high/'patch.npz',index=ids,amplitude_mm=update.astype('f'),weight=trust.astype('f'),
             visible=seen,xy=xy,offset=location)
    write(high/'audit.json',stats)
    from .final_bake import bake_displacements
    bake_displacements(high,topology,inspection,v,n,q,uv,observed,generated,CONFIG['textures']['displacement_mm'])
    return stats


def proposal(parent,folder,cfg,view):
    """Re-estimate the fine relief on directionally coherent lip texture, screen it for self-occlusion and contact, bake the edited sculpt and re-seat the hair guides."""
    from .anchor import proposal as seat
    cv.setNumThreads(6)
    opt=read(ROOT/'configs/striations.json')
    src=CP/cfg['material']['bake_dir']
    high=folder/'sculpt'
    complete=high/'topology.json'
    if not complete.exists() or not (high/'audit.json').exists():
        reconstruct(parent,folder,src,view,opt)
    topology=read(complete)
    if topology['contact']['minimum_over_42mm']<0. or topology['non_neighbor_intersections'] or (
          topology['triangle_reversals'] or topology['backfacing_normals'] or topology['bake_coverage']<.997):
        raise ValueError('Invalid visibility-limited lip sculpt')
    cfg['material']['bake_dir']=high.relative_to(CP).as_posix()
    groom=seat(parent,folder,cfg,view)
    cfg.update(quality=opt['samples'])
    return dict(heights=read(high/'audit.json'),contact=topology['contact'],groom=groom)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    source=selected()[0]
    _,photo,images,area,seam,px=local_images(source,[parent,folder])
    a,b=assess(photo,images,area,seam,px)
    _,weight=evidence(photo,area,seam,px)
    # Independent image correlation is recorded for the full area as well as
    # for the subset where there actually was orientation evidence.
    roi=area*smooth(weight/.2)
    def focused(img):
        err=transversal(img-photo,px)
        return np.sqrt(np.average(np.mean(err**2,axis=2),weights=np.maximum(roi,1.e-8)))
    first,last=(focused(im) for im in images)
    ssim=[metrics['regions']['lips']['ssim'] for metrics in [before,after]]
    return last<first and b['rms']<a['rms']*1.018 and ssim[1]>ssim[0]-.0018,dict(
        original=a,trial=b,measured_bands_rms=[first,last],ssim=ssim)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .analyze_photos import selected
    pos,photo,images,area,seam,px=local_images(selected()[0],[])
    _,support=evidence(photo,area,seam,px)
    reason='' if (support>.1).sum()>=70 else 'No locally reliable resolved lip bands'
    search(sys.modules[__name__],'slopes','lip_relief','p77_striae','front face bare_face left45',reason)
