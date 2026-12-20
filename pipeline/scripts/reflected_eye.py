"""Exclusion exposures for diagnosing the colour of the inner upper lash line."""
import numpy as np
import cv2 as cv
from .common import read,write,ROOT,CP,digest
from .regions import blur
WORK=CP/'feedback'
OPT=read(ROOT/'configs/reflected-eye.json')


def mark(reference,img,area,scale):
    if img.shape!=reference.shape or area.shape!=img.shape[:2] or area.sum()<25 or scale<=0:
        raise ValueError('Invalid ocular evidence area')
    def focus(rgb):
        x=rgb[:,:,0]-.60*rgb[:,:,1]-.40*rgb[:,:,2]
        return x-blur(x,scale*2.)
    diff=focus(img)-focus(reference)
    return dict(red=float(np.percentile(diff[area],98)),peak=float(np.max(diff[area])),
                mae=float(abs(reference-img)[area].mean()),p90=float(np.percentile(abs(diff[area]),90)))


def prepare(view,opt=OPT):
    native=list(view['rgb'].shape[1::-1])
    h=opt['resolution']
    size=[round(native[0]*h/native[1]),h]
    scale=np.array(size)/native
    unit=view['row']['face_width_px']/710.
    anchor=view['pts'][opt['anchor'],:2]
    q=(np.array(opt['region']).reshape(-1,2)*unit+anchor)*scale
    box=np.rint(q).astype(int).ravel().tolist()
    center=(anchor+np.array(opt['inspection_px'])*unit)*scale
    return native,size,box,center,scale[1]*unit


def study(src,folder,view,opt=OPT,cpu=False):
    from .feedback import load_rgb
    from .generate_textures import png
    from .optical_series import check
    from .runtime import blender
    from .production_batches import on
    from .waterline import border
    from .exposure_cache import retain_cpu
    native,size,box,center,px=prepare(view,opt)
    rect=(np.asarray(box)+opt['margin']*np.array([-1,-1,1,1])).tolist()
    plan=dict(model=digest(src/'portrait.blend'),native=native,resolution=size,border=border(rect,size),
         seed=opt['seed'],samples=opt['samples'],trials=[dict(params=[name]) for name in opt['views']],
         config=opt,program=digest(ROOT/'scripts/probe_reflected_eye.py'))
    doc=folder/'plan.json'
    if not doc.is_file():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Changed reflection experiment')
    record=folder/'series.json'
    if not record.is_file():
        blender('Limbus illumination isolation','probe_reflected_eye',folder,file=src/'portrait.blend',
                log=folder/'cycles.log')
    if not check(folder,read(record)):
        if cpu:
            raise ValueError('Mismatched diagnostics')
        retain_cpu(folder)
        with on('CPU'):
            return study(src,folder/'cpu',view,opt,True)
    a,b,c,d=box
    y,x=np.mgrid[b:d,a:c]
    roi=np.hypot(x-center[0],y-center[1])<opt['radius_px']*px
    ref=cv.resize(view['rgb'],tuple(size),interpolation=cv.INTER_CUBIC)[b:d,a:c].astype('f')/255.
    imgs=[ref]
    results={}
    for j,key in enumerate(opt['views']):
        frame=load_rgb(folder/f'{j:03d}.png')[b:d,a:c]
        row=mark(ref,frame,roi,px)
        results[key]=row
        print('Limbus',key,row,flush=True)
        imgs.append(frame)
    png(folder/'comparison.png',np.vstack([np.hstack(imgs[i:i+2]) for i in range(0,len(imgs),2)]))
    write(folder/'findings.json',dict(series=digest(record),scores=results))
    return results


class Unavailable(ValueError):
    pass


def lightgroups(cfg):
    sections=[s['strips']['emitters'] for s in cfg.get('inherited',[])+[cfg.get('native',{})]
              if 'strips' in s]
    if len(sections)>1:
        raise Unavailable('More than one physical light rig')
    window=cfg.get('optical_scene',{}).get('detailed',{}).get('window',{}).get('panels',[])
    if not window:
        raise Unavailable('No registered reflection panels')
    names=[f'Window bank • {j:02d}' for j in range(len(window))]
    if sections:
        names.extend(f'Optical slot • {j:02d}' for j in range(len(sections[0])))
    groups={f'Panel{i:02d}':k for i,k in enumerate(names)}
    groups.update(Room='WORLD',Fixed=None)
    return groups


def isolate(src,folder,view):
    from .emitter_balance import measure
    cfg=read(src/'params.json')
    sources=lightgroups(cfg)
    return measure(src,folder/'linear',view,False,dict(params=[0,0.,0.,0.]),sources)
