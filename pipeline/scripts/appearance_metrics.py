"""Independent local comparisons in normalized SFace crops and DINOv2 patches."""
from pathlib import Path
import numpy as np
import cv2 as cv
from .common import CP,ROOT,MODELS,read,write,digest
from .regions import blur

OPT=read(ROOT/'configs/appearance-metrics.json')


def frame(mask,padding):
    y,x=np.nonzero(mask)
    if not len(x):
        raise ValueError('Empty portrait mask')
    m=round(padding*max(np.ptp(x),np.ptp(y)))
    h,w=mask.shape
    return (max(0,x.min()-m),max(0,y.min()-m),min(w,x.max()+1+m),min(h,y.max()+1+m))


def aperture(image,subject,regions,rect,size,stride):
    l,t,r,b=rect
    window=np.s_[t:b,l:r]
    ratio=size/max(r-l,b-t)
    shape=tuple(max(1,round(q*ratio/stride)) for q in (r-l,b-t))
    wh=tuple(k*stride for k in shape)
    mask=subject[window].astype('uint8')
    distance=cv.distanceTransform(mask,cv.DIST_L2,5)
    support=np.clip(distance/6.,0.,1.)
    support=support*support*(3.-2.*support)
    field=.41+(image[window]-.41)*support[:,:,None]
    shrink=lambda a:cv.resize(a.astype('f'),shape,interpolation=cv.INTER_AREA)
    weights={k:shrink(area[window]*support) for k,area in regions.items()}
    return cv.resize(field,wh,interpolation=cv.INTER_AREA),weights


def angular(target,sample):
    n=lambda a: np.linalg.norm(a,axis=-1)
    norm=np.maximum(1.e-9,n(target)*n(sample))
    return 1.-np.clip(np.sum(target*sample,axis=-1)/norm,-1.,1.)


def aggregate(distance,weights):
    return {k:float(np.sum(distance*mask)/mask.sum()) for k,mask in weights.items()
             if mask.sum()>1.e-6}


def selected_face(view):
    from .evaluate import sample_regions
    masks=sample_regions(view)
    subject=masks['head'].copy()
    if 'outline' in view['ann']:
        y,x=np.mgrid[:subject.shape[0],:subject.shape[1]]
        coords=np.array(view['ann']['outline'])
        subject&=(y<=coords[:,1].max()+.014*view['row']['face_width_px'])
    else:
        subject[round(view['pts'][152,1]+.02*view['row']['face_width_px']):]=False
    return subject,masks


def prepare_weights(opt):
    from .bootstrap import fetch
    dest=MODELS/'dinov2'
    dest.mkdir(exist_ok=True)
    for file,sha in opt['hashes'].items():
        fetch(dest/file,sha,opt['url']+file)


def infer(work,folder,prefer):
    from .runtime import execute,graphics_slot
    from contextlib import nullcontext
    import sys,os
    py=os.getenv('PORTRAIT_TORCH_PYTHON','/usr/bin/python3')
    attempts=[(py,prefer),(py,'CPU'),(sys.executable,'CPU')]
    errors=[]
    for i,(interpreter,device) in enumerate(dict.fromkeys(attempts)):
        try:
            with (graphics_slot() if device=='HIP' else nullcontext()):
                execute([interpreter,'-m','scripts.patch_network',work,device],
                      folder/f'perceptual_{i}.log','Appearance '+device)
            return
        except (RuntimeError,OSError) as exc:
            errors.append(str(exc))
    raise RuntimeError('Local patch comparison failed. '+' | '.join(errors))


def compare_many(candidates,folder,device=None,opt=OPT):
    """All local: only the cosine discrepancy per image patch leaves the torch process."""
    import tempfile,os
    from .analyze_photos import selected
    from .common import CACHE,REPORT
    from .evaluate import recognize
    from .feedback import load_rgb
    from .generate_textures import png
    prepare_weights(opt)
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    view=selected()[0]
    subject,masks=selected_face(view)
    rect=frame(subject,opt['padding'])
    a=view['rgb']
    h,w=a.shape[:2]
    anchor=recognize(a,view['pts'])
    reference=a.astype('f')/255.
    results={}
    paths=list(candidates.values())
    with tempfile.TemporaryDirectory(dir=CACHE,prefix='patch-eval-') as tmp:
        work=Path(tmp)
        write(work/'settings.json',dict(**opt,count=len(paths)))
        mask_table={}
        for key,path in enumerate([None]+paths):
            img=reference if not key else load_rgb(path,(w,h))
            if key:
                b=np.rint(img*255).astype('uint8')
                match=recognize(b,view['pts'])
                tag=list(candidates)[key-1]
                results[tag]=dict(sface_shared_landmarks=float(anchor@match),
                                  image_sha256=digest(path),scales=[],distances={})
            for size in opt['sizes']:
                face,weights=aperture(img,subject,masks,rect,size,opt['stride'])
                mask_table[size]=weights
                np.save(work/(f'{size}_{key}.npy'),face)
        prefer=device or os.getenv('PORTRAIT_DEVICE',read(REPORT/'environment.json')['render']['cycles'])
        infer(work,folder,prefer)
        meta=read(work/'inference.json')
        for index,(tag,row) in enumerate(results.items(),1):
            heat=None
            for size in opt['sizes']:
                scales=np.load(work/f'{size}_{index}_distance.npy')
                if scales.shape[0]!=len(opt['blocks']) or not np.isfinite(scales).all():
                    raise ValueError('Invalid returned distances')
                average=np.average(scales,weights=opt['gain'],axis=0).astype('f')
                score=aggregate(average,mask_table[size])
                row['scales'].append(dict(edge=size,regions=score))
                heat=average
            for name in row['scales'][0]['regions']:
                row['distances'][name]=np.mean([a['regions'][name] for a in row['scales']])
            available=[k for k in opt['area_weights'] if k in row['distances']]
            row['weighted_distance']=np.average([row['distances'][k] for k in available],
                                            weights=[opt['area_weights'][k] for k in available])
            color=cv.applyColorMap(np.rint(255*np.clip(heat/.72,0.,1.)).astype('uint8'),cv.COLORMAP_MAGMA)
            maps=cv.resize(color,None,fx=14,fy=14,interpolation=cv.INTER_NEAREST)
            cv.imwrite(str(folder/(tag+'_distance.png')),maps)
            write(folder/(tag+'.json'),row)
    summary=dict(runs=results,network=meta,settings=opt,source_rectangle=rect,
        limitations='SFace with one shared face alignment and separate DINOv2 patch distances, in-sample. DINOv2 is a visual feature model, not an identity recognizer. No descriptors are retained.')
    write(folder/'scores.json',summary)
    return summary
