"""Compare paired material changes in the recovered camera and a lensless diagnostic view."""
from .common import CP,read,write,digest


def resized(box,size,target):
    import math
    if min(*size,*target)<=0 or abs(size[0]*target[1]/size[1]-target[0])>1.:
        raise ValueError('Pigment control must preserve the sensor aspect ratio')
    return [(math.floor if i<2 else math.ceil)(v*target[i%2]/size[i%2])
            for i,v in enumerate(box)]


def capture(src,lab,view,variants,box,seed,samples,conditions=((False,False),(True,True)),cpu=False,target=None):
    from .runtime import blender
    from .production_batches import on
    from .optical_series import check
    from .waterline import border
    from .exposure_cache import retain_cpu
    size=list(view['rgb'].shape[1::-1])
    trials=[]
    for i,item in enumerate(variants):
        for bare,hidden in conditions:
            trials.append(dict(item,index=i,params=[i,bare,hidden],bare=bare,hide_brows=hidden))
    spec=dict(model=digest(src/'portrait.blend'),trials=trials,box=box,resolution=size,
             border=border(box,size),samples=samples,seed=seed,optics='05 • Spectacles')
    if target is not None:
        area=resized(box,size,target)
        spec.update(native=size,native_box=box,resolution=target,box=area,border=border(area,target))
    plan=lab/'plan.json'
    if not plan.exists():
        write(plan,spec)
    if read(plan)!=spec:
        raise ValueError('Stale registered material series')
    summary=lab/'series.json'
    if not summary.is_file():
        blender('Registered skin controls','probe_pigment_delta','study',lab,file=src/'portrait.blend',
              log=lab/'cycles.log')
    rows=read(summary)
    if check(lab,rows):
        for r,v in zip(rows,trials,strict=True):
            record=r['geometry']
            if (record['bare']!=v['bare'] or record['hide_brows']!=v['hide_brows']
                or record['channels']!=v.get('channels',{})):
                raise ValueError('Mismatched material or visibility settings')
        return lab
    if cpu:
        raise ValueError('Unpaired skin renders')
    retain_cpu(lab)
    with on('CPU'):
        return capture(src,lab/'cpu',view,variants,box,seed,samples,conditions,True,target)


def export(parent,dst,key,corrected):
    import cv2 as cv
    import numpy as np
    src=parent/(key+'.png')
    output=dst/src.name
    rec=output.with_suffix('.json')
    dst.mkdir(exist_ok=True,parents=True)
    data=np.clip(corrected*65535.+.5,0.,65535.).astype('u2')
    if data.ndim==3:
        data=data[:,:,::-1]
    if not output.exists() or not rec.exists():
        tmp=output.with_suffix('.partial.png')
        if not cv.imwrite(str(tmp),data,[cv.IMWRITE_PNG_COMPRESSION,3]):
            raise IOError('Cannot store a 16-bit skin projection')
        tmp.replace(output)
        write(rec,dict(source=digest(src),sha=digest(output)))
    info=read(rec)
    if (digest(output)!=info['sha'] or digest(src)!=info['source'] or
              not np.array_equal(cv.imread(str(output),cv.IMREAD_UNCHANGED),data)):
        raise ValueError('Texture differs from the requested registered edit')
    return info


def adopt(folder,src,key,record):
    import shutil
    from .mesh_audit import seam_statistics
    from .generate_textures import load_level
    from .palpebral import map_data
    before=folder/(key+'.png')
    after=CP/record['folder']/before.name
    doc=record['channels'][key]
    if digest(before)!=doc['source'] or digest(after)!=doc['sha']:
        raise ValueError('Unrecognised base or result material')
    _,_,q,uv=load_level(0,1)
    seams=[seam_statistics(q,uv,map_data(path)) for path in (before,after)]
    if any(seams[1][k]>seams[0][k]+.0003 for k in ('max_abs_rgb_255','mean_abs_rgb_255','p95_abs_rgb_255')):
        raise ValueError('Pigment edit changed UV seams')
    tmp=before.with_suffix('.partial.png')
    shutil.copyfile(after,tmp)
    tmp.replace(before)
    return dict(doc,seams=seams)
