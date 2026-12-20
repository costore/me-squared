"""Bidirectional, motion-compensated screening of the original Cycles frames.

Predict the centre from its two neighbours alone. Neither the motion nor the
confidence mask sees the centre frame. A bad sample cannot hide itself by
driving the estimated flow to an arbitrary location. No output pixels change.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from .common import ROOT,read,digest,write

OPT=read(ROOT/'configs/orbit-continuity.json')


def triplets(count,indices):
    keep=set(indices)
    if count<4 or not keep or len(keep)!=len(indices) or min(keep)<0 or max(keep)>=count:
        raise ValueError('Invalid orbit frame indices')
    return [((i-1)%count,i,(i+1)%count) for i in sorted(keep)
            if (i-1)%count in keep and (i+1)%count in keep]


def triplet(a,b,c,opt=OPT):
    import cv2 as cv
    if (any(not isinstance(f,np.ndarray) or f.ndim!=2 or f.dtype!=np.uint8 for f in (a,b,c))
            or a.shape!=b.shape or c.shape!=b.shape or min(a.shape)<opt['min_step']):
        raise ValueError('Expected equal 8-bit grey frames')
    h,w=a.shape
    y,x=np.mgrid[:h,:w].astype('f')
    xy=np.stack([x,y],2)
    def inverse(source,target):
        flow=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow.setUseSpatialPropagation(True)
        field=flow.calc(source,target,None)
        points=xy
        for _ in range(3):
            points=xy-.5*cv.remap(field,points,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        coords=[points[:,:,k] for k in range(2)]
        pad=opt['border']
        valid=np.logical_and.reduce([(q>=pad)&(q<n-pad) for q,n in zip(coords,[w,h])])
        return points,valid
    left,kl=inverse(a,c)
    right,kr=inverse(c,a)
    mask=kl&kr
    def length(p):
        return cv.magnitude(p[:,:,0],p[:,:,1])
    mask&=length(left+right-2*xy)<opt['symmetry_px']
    mask&=length(left-right)<opt['max_step_height']*h
    def smooth(image):
        return cv.GaussianBlur(image.astype('f'),(5,5),opt['sigma'])
    def sample(im,grid):
        return cv.remap(smooth(im),grid,None,cv.INTER_LINEAR)
    before,after=sample(a,left),sample(c,right)
    gap=np.abs(before-after)
    mask&=gap<opt['agreement_codes']
    mask=cv.erode(mask.astype('u1'),np.ones((3,3),'u1'))!=0
    forecast=(before+after)*.5
    variation=cv.magnitude(*[cv.Sobel(forecast,cv.CV_32F,dx,dy,scale=1./8)
                             for dx,dy in [(1,0),(0,1)]])
    residual=np.abs(smooth(b)-forecast)
    low=np.maximum(0.,residual-.5*gap-opt['gradient_allowance']*variation)
    k=min(h,w,opt['patch'])
    hits=cv.boxFilter((mask&(low>opt['strong_error'])).astype('f'),-1,(k,k),borderType=cv.BORDER_CONSTANT)
    _,peak,_,where=cv.minMaxLoc(hits)
    # Limit reported errors to the central column containing the portrait.
    # The dense-defect detector above still covers the entire camera frame.
    center=np.abs(x-(w-1)*.5)<=.5*h*opt['width_ratio']
    keep=mask&center
    valid=float(keep.sum()/center.sum())
    if not keep.any():
        raise ValueError('No reliable temporal correspondence')
    error=residual[keep]
    mean=float(error.mean())
    ok=(valid>=opt['min_valid'] and peak<=opt['max_density'] and mean<=opt['max_mean'])
    return dict(mean=mean,p99=float(np.percentile(error,99.)),valid=valid,peak=peak,
          xy=list(where),width=k,ok=bool(ok),size=[w,h])


def inspect(folder,count,indices=None,opt=OPT):
    import cv2 as cv
    cv.setNumThreads(1)
    folder=Path(folder)
    frames=triplets(count,list(range(count)) if indices is None else indices)
    if not frames:
        raise ValueError('No contiguous triplet')
    @lru_cache(maxsize=6)
    def load(i):
        p=folder/f'{i:04d}.png'
        raw=cv.imread(str(p),cv.IMREAD_GRAYSCALE) if p.is_file() else None
        if raw is None:
            raise ValueError('Missing Cycles orbit frame '+str(i))
        height=opt['height']
        h,w=raw.shape
        if h>height:
            raw=cv.resize(raw,(round(w*height/h),height),interpolation=cv.INTER_AREA)
        return raw
    results=[]
    for i,j,k in frames:
        r=triplet(load(i),load(j),load(k),opt)
        results.append(dict(frame=j,**r))
    failed=[r['frame'] for r in results if not r['ok']]
    return dict(expected=count,count=len(results),wrap=frames[0][1]==0,ok=not failed,
       failed=failed,frames=results,options=opt,
       median=float(np.median([r['mean'] for r in results])),
       worst_mean=max(results,key=lambda v:v['mean'])['frame'],
       max_density=max(r['peak'] for r in results),
       minimum_valid=min(r['valid'] for r in results))


def ensure(folder,count,recover,opt=OPT):
    """Archive isolated defects, never apply temporal filtering or frame interpolation."""
    from time import time_ns
    from .pixel_audit import archive
    for attempt in range(opt['retries']+1):
        report=inspect(folder,count,opt=opt)
        if report['ok']:
            return report
        failed=report['failed']
        if attempt==opt['retries'] or len(failed)>max(2,count//10):
            raise ValueError('Orbit continuity failed at '+str(failed))
        target=folder/'motion-retries'/str(time_ns())
        target.mkdir(exist_ok=False,parents=True)
        paths=[folder/f'{i:04d}.png' for i in failed]
        write(target/'failure.json',dict(report=report,files={p.name:digest(p) for p in paths}))
        for p in paths:
            archive(p,target)
        recover(failed)
    raise RuntimeError('Invalid motion retry policy')


def validate(report,count,opt=OPT):
    if (report['expected']!=count or report['count']!=count or not report['ok'] or
            not report['wrap'] or report['options']!=opt or report['failed'] or
            [r['frame'] for r in report['frames']]!=list(range(count))):
        raise ValueError('Incomplete motion screening')
    rows=report['frames']
    if any((not r['ok'] or not 0.<=r['mean']<=opt['max_mean'] or not 0<=r['p99']<=255 or
            not 0.<=r['peak']<=opt['max_density'] or not opt['min_valid']<=r['valid']<=1.
            or r['width']!=opt['patch'] or len(r['xy'])!=2 or
            any(not 0<=x<n for x,n in zip(r['xy'],r['size'],strict=True))) for r in rows):
        raise ValueError('Failed motion observations')
    if (report['median']!=np.median([r['mean'] for r in rows]) or
            report['worst_mean']!=max(rows,key=lambda v:v['mean'])['frame'] or
            report['max_density']!=max(r['peak'] for r in rows) or
            report['minimum_valid']!=min(r['valid'] for r in rows)):
        raise ValueError('Inconsistent motion summary')


def proof(folder,source,options):
    from .production_batches import on
    from .runtime import blender
    from .pixel_audit import guarantee
    cfg=read(folder/'orbit.json')
    count=options['frames']
    paths=[folder/f'{i:04d}.png' for i in range(count)]
    def cpu(ids):
        print('Rechecking Cycles exposures on CPU',ids,flush=True)
        with on('CPU'):
            blender('Orbit recovery','turntable','--folder',folder,'--size',options['video_size'],
                    '--frames',count,'--track',folder/'track.json','--fixed-samples',cfg['samples'],
                    '--choose',*ids,file=source,log=folder/f'motion-retry-{ids[0]:04d}.log')
    def recover(ids):
        cpu(ids)
        pixels=guarantee(paths,lambda files:cpu([int(f.stem) for f in files]),folder/'quality-retries')
        write(folder/'pixels.json',pixels)
    result=ensure(folder,count,recover)
    validate(result,count)
    result['pixel_record']=digest(folder/'pixels.json')
    return result


def extend(stage):
    if stage.label!='turntable':
        return stage
    from dataclasses import replace
    from .common import CONFIG
    from .movie import MOVIE,FRAMES
    from . import orbit_codec,orbit_page
    from .pipeline import files_in
    target=MOVIE.parent/'inspect'
    def produce():
        stage.action()
        orbit_page.publish(FRAMES,MOVIE,target)
    def verify():
        files,summary=stage.validate()
        movie=read(MOVIE.with_suffix('.json'))
        motion=movie['continuity']
        validate(motion,movie['frames'])
        if motion['pixel_record']!=digest(FRAMES/'pixels.json'):
            raise ValueError('Motion check predates frame corrections')
        options=CONFIG['render']
        codec=movie['encoding']
        orbit_codec.confirm(FRAMES,MOVIE,codec,options['fps'],options['orbit']['crf'],
                           options['frames'],movie['dimensions'])
        orbit_page.verify(FRAMES,MOVIE,target)
        return [*files,*files_in(FRAMES/'encode',target)],dict(summary,codec=codec['choice'],
                   median_motion_error=motion['median'],peak_density=motion['max_density'])
    extra=[ROOT/'scripts'/f'orbit_{s}.py' for s in ('continuity','codec')]
    extra+=[ROOT/'configs'/f'orbit-{s}.json' for s in ('continuity','codec')]
    extra+=[ROOT/'scripts/orbit_page.py',orbit_page.TEMPLATE]
    return replace(stage,action=produce,validate=verify,managed=lambda:[*stage.managed(),target],
                   files=[*stage.files,*extra])
