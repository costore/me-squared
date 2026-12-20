"""Invert true displaced, refracted Cycles footprints at pixel and texel centres."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import cv2 as cv
import numpy as np
from .common import CP,ROOT,read,write,digest
from .regions import smooth,linear
from .raster import rasterize,sample,interpolate
from .feedback import load_rgb

OPT=read(ROOT/'configs/ray-map.json')
RESULT=CP/'24_registration'


def recover(raw,atlas):
    if (not np.isfinite(raw).all() or raw.ndim!=3 or raw.shape[2]!=3 or
           raw.max()>1.17 or raw.min()<-.03):
        raise ValueError('Missing or corrupt UV rays')
    visible=raw[:,:,2]
    uv=raw[:,:,:2]/np.maximum(.004,visible[:,:,None])
    x,y=np.moveaxis(uv,-1,0)
    ok=(x>=0.)&(x<=1.)&(y>=0.)&(y<=1.)
    texcoord=np.dstack([x*atlas[1]-.5,(1.-y)*atlas[0]-.5]).astype('f')
    return texcoord,smooth((visible-.77)/.21)*ok


def faces(points,weight,limit):
    h,w=weight.shape
    base=np.arange(h*w,dtype='i').reshape(h,w)[:-1,:-1].ravel()
    tri=np.vstack([np.c_[base,base+1,base+w],np.c_[base+w+1,base+w,base+1]])
    ids=weight.ravel()
    tri=tri[ids[tri].min(1)>.1]
    values=points.reshape(-1,2)[tri]
    v=values[:,1]-values[:,0]
    u=values[:,2]-values[:,0]
    cross=abs(v[:,0]*u[:,1]-v[:,1]*u[:,0])
    length=np.maximum.reduce([np.sum(z*z,axis=1) for z in (u,v,u-v)])
    return tri[(length<limit**2)&(cross>.018*length)]


def reverse(points,weight,atlas,source,limit):
    """Piecewise-affine inverse. UV island edges, hidden pixels and zero-area folds are cut."""
    h,w=points.shape[:2]
    tri=faces(points,weight,limit)
    y,x=np.mgrid[:h,:w].astype('f')
    codes=np.stack([(x+.5)*(source[1]/w)-.5,(y+.5)*(source[0]/h)-.5,weight],-1)
    _,idx,bary=rasterize(points.reshape(-1,2),tri,1.-weight.ravel(),atlas[1],atlas[0])
    pixel=interpolate(codes.reshape(-1,3),tri,idx,bary)
    return pixel[:,:,:2],pixel[:,:,2]


def audit(control,xy,texture,weight):
    mask=weight>.9
    if not mask.any():
        raise ValueError('No camera-visible UV sites')
    target=sample(texture,xy[mask])
    err=abs(target-control[mask]).mean(1)
    return dict(count=len(err),l1=err.mean(),q_rgb=np.percentile(err,[50,90,98,99.9]))


def capture(parent,folder,opt=OPT):
    from .runtime import blender
    folder.mkdir(exist_ok=True,parents=True)
    source=dict(sha=digest(parent/'portrait.blend'),parent=parent.name,options=opt)
    path=folder/'source.json'
    if path.exists() and read(path)!=source:
        raise ValueError('A different scene owns this UV measurement')
    write(path,source)
    status=folder/'valid.json'
    if not status.exists():
        blender('skin-footprints','probe_mapping',folder,file=parent/'portrait.blend',log=folder/'capture.log')
    record=read(status)
    if record['source']!=digest(path) or any(digest(folder/(k+'.exr'))!=v for k,v in record['files'].items()):
        raise ValueError('Invalid attenuation or UV files')
    return record


def exposure(folder,key):
    file=folder/(key+'.exr')
    raw=cv.imread(str(file),cv.IMREAD_UNCHANGED)
    if raw is None or raw.ndim!=3:
        raise ValueError('Missing linear EXR data')
    return np.ascontiguousarray(raw[:,:,:3][:,:,::-1])


def ray_errors(screen,texels,predicted,original):
    # Map pixel coordinates to the measured field, including percentage rounding.
    rc=(screen+.5)*np.asarray(texels.shape[1::-1])/original[::-1]-.5
    delta=np.linalg.norm(sample(texels,rc)-predicted,axis=1)
    return delta


def invert(parent,folder,opt=OPT):
    from .analyze_photos import selected
    from .generate_textures import png
    from .local_fit import project
    from .evaluate import sample_regions
    from .regions import blur
    import shutil
    capture(parent,folder,opt)
    cfg=read(parent/'params.json')
    view=selected()[0]
    source=view['rgb'].shape[:2]
    alb=linear(load_rgb(parent/'albedo.png'))
    atlas=alb.shape[:2]
    direct=exposure(folder,'control')
    observable=exposure(folder,'visible')
    skin=exposure(folder,'bare')
    xy,trust=recover(skin,atlas)
    screen,weight=reverse(xy,trust,atlas,source,opt['uv_edge_texel_limit'])
    quality=audit(direct,xy,alb,trust)
    pc=skin[:,:,2]
    vis=np.clip(observable[:,:,2]/np.maximum(.016,pc),0.,1.)
    ambiguous=np.linalg.norm(sample(alb,xy)-direct,axis=2)
    stable=smooth((.067-ambiguous)/.048)
    native=lambda z:cv.resize(z,source[::-1],interpolation=cv.INTER_LINEAR)
    visibility=native(trust*stable)
    fibre=native(vis)
    png(folder/'hits.png',np.stack([visibility,visibility*fibre,blur(visibility*fibre,2.23)],2))
    png(folder/'trial.png',np.clip(direct,0.,1.)**(1/2.2))
    png(folder/'albedo_error.png',np.clip(ambiguous*22.,0.,1.))
    np.savez(folder/'visibility.npz',surface=visibility,fibre=fibre)
    # Compare the earlier analytic registration, which deliberately blocks
    # unseen sides. Keep that anatomical gate while replacing the pixel sites.
    original=folder/'geometric.npz'
    if not original.exists():
        if not (folder/'delta.npy').exists():
            shutil.copyfile(parent/'delta.npy',folder/'delta.npy')
        project(folder)
        (folder/'registered.npz').replace(original)
    with np.load(original) as f:
        p,w,idx=f['screen'],f['trust'],f['index']
    texels=np.c_[idx%atlas[1],idx//atlas[1]]
    located=screen.reshape(-1,2)[idx]
    ok=weight.ravel()[idx]*sample(visibility,located)
    valid=ok>.26
    dist=np.linalg.norm(p-located,axis=1)
    valid&=dist<13.7
    current=ray_errors(located,xy,texels,source)
    prev=ray_errors(p,xy,texels,source)
    half=ray_errors(p-.5,xy,texels,source)
    w=w*ok*smooth((.587-current)/.452)
    # Suppress mixed samples instead of using the nominal cage at those locations.
    used=valid&(w>.003)
    if used.sum()<opt['min_supported_texels']:
        raise ValueError('Insufficient displaced skin correspondences')
    def check(sel):
        if sel.sum()<205:
            return dict(count=int(sel.sum()))
        q=lambda values:np.percentile(values[sel],[50,90,98],axis=0)
        return dict(count=int(sel.sum()),motion_px=q(located-p),magnitude_px=q(dist),
            previous_texels=q(prev),centred_texels=q(half),current_texels=q(current))
    details={'surface':check(used)}
    masks=sample_regions(view)
    for name in ['skin','lips','periocular','nose','beard','forehead']:
        if name in masks:
            details[name]=check(used&(sample(masks[name].astype('f'),located)>.44))
    np.savez(folder/'registered.npz',index=idx[used],screen=located[used],trust=w[used].astype('f'))
    config=dict(geometry=digest(parent/'delta.npy'),albedo=digest(parent/'albedo.png'),
      sculpt=cfg['material']['bake_dir'],lens=digest(parent/'optics.npz'),camera=cfg['camera'],
      source=parent.name,fitted_pixels=quality,regions=details,options=opt,
      shader_control='Cycles emission, true displacement plus optical refraction. No color or lighting injected.')
    config['pass']=bool(quality['l1']<opt['max_control_error'] and
       details['surface']['current_texels'][1]<opt['max_trip_error'] and
       details['surface']['current_texels'][0]<details['surface']['centred_texels'][0])
    for key in ['registered','visibility']:
        config[key]=digest(folder/(key+'.npz'))
    write(folder/'measurements.json',config)
    return config


def install(parent,folder,src=RESULT):
    import shutil
    report=read(src/'measurements.json')
    if not report['pass']:
        raise ValueError('UV calibration did not meet control limits')
    cfg=read(parent/'params.json')
    if (digest(parent/'optics.npz')!=report['lens'] or digest(parent/'delta.npy')!=report['geometry']
          or cfg['material']['bake_dir']!=report['sculpt'] or
          any(cfg['camera'][k]!=report['camera'][k] for k in ['zoom','shift_x','shift_y'])):
        raise ValueError('Changed camera or surface since footprint calibration')
    for key in ['registered','visibility']:
        if report[key]!=digest(src/(key+'.npz')):
            raise ValueError('UV data changed')
    shutil.copyfile(src/'registered.npz',folder/'registered.npz')
    return report


if __name__=='__main__':
    from .feedback import WORK
    parent=WORK/read(WORK/'whiskers.json')['best']
    result=invert(parent,RESULT)
    if not result['pass']:
        raise RuntimeError('Invalid Cycles UV registration')
