"""Report isolated chroma corruption after denoising, including interior tile defects."""
from pathlib import Path
import numpy as np
from .common import ROOT,read,digest,write

OPT=read(ROOT/'configs/pixel-audit.json')


def inspect(image,cfg=OPT):
    """Measure a 3x3 opponent-colour median residual without modifying any sample."""
    import cv2 as cv
    if (image is None or image.ndim!=3 or image.shape[2]!=3 or
           image.dtype not in (np.uint8,np.uint16) or min(image.shape[:2])<5):
        raise ValueError('Expected an RGB 8 or 16 bit render')
    if image.dtype==np.uint16:
        image=cv.convertScaleAbs(image,alpha=1./257.)
    a,g,c=cv.split(np.ascontiguousarray(image))
    def opponent(channel):
        d=cv.subtract(channel,g,dtype=cv.CV_16S)
        return cv.absdiff(d,cv.medianBlur(d,3))
    error=cv.max(opponent(a),opponent(c))
    mask=(error>cfg['chroma_code']).astype('u1')
    k=min(*image.shape[:2],cfg['patch'])
    hits=cv.boxFilter(mask,cv.CV_32F,(k,k),normalize=False,borderType=cv.BORDER_CONSTANT)
    _,peak,_,center=cv.minMaxLoc(hits)
    density=peak/(k*k)
    return dict(ok=bool(density<=cfg['max_density']),center=list(center),count=cv.countNonZero(mask),
                 maximum=int(peak),density=float(density),width=k)


def file(path,cfg=OPT):
    import cv2 as cv
    return inspect(cv.imread(str(path),-1),cfg)


def scan(files,dest,cfg=OPT):
    import cv2 as cv
    cv.setNumThreads(1)
    photos={}
    for f in sorted(set(map(Path,files))):
        res=file(f,cfg)
        name=str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f)
        photos[name]=dict(res,sha=digest(f))
        if not res['ok']:
            print('Reject',name,res,flush=True)
    results=dict(options=cfg,images=photos,passed=sum(int(v['ok']) for v in photos.values()))
    write(dest,results)
    return results


def affected(tiles,rec):
    x,y=rec['center']
    n=rec['width']//2
    return [row['index'] for row in tiles for a,b,c,d in [row['box']]
            if x+n>=a and x-n<c and y+n>=b and y-n<d]


def archive(path,dest):
    dest.mkdir(exist_ok=True,parents=True)
    for old in [path,path.with_suffix('.json')]:
        if old.is_file():
            target=dest/old.name
            if target.exists():
                raise FileExistsError(target)
            old.rename(target)


def guarantee(paths,recover,archive_dir,cfg=OPT,tiles=None):
    """Preserve corrupt files and request a new Cycles exposure. No pixel filtering."""
    import time
    paths=list(map(Path,paths))
    records={}
    if len({f.name for f in paths})!=len(paths) or not paths:
        raise ValueError('Check a non-empty set of uniquely named images')
    remaining=paths
    for cycle in range(cfg['retry']+1):
        for path in remaining:
            records[path.name]=dict(file(path,cfg),sha=digest(path))
        failed=[f for f in remaining if not records[f.name]['ok']]
        if not failed:
            return records
        if cycle>=cfg['retry']:
            raise ValueError('Repeated chroma corruption '+str(failed))
        for path in failed:
            target=archive_dir/(path.stem+'-'+str(time.time_ns()))
            target.mkdir(parents=True)
            result=records[path.name]
            write(target/'failure.json',dict(name=path.name,measurement=result,options=cfg))
            print('Re-rendering after chroma check',path,result,flush=True)
            if tiles:
                root=tiles/path.stem
                manifest=read(root/'manifest.json')
                for i in affected(manifest['tiles'],result):
                    archive(root/('%03d.png'%i),target/'tiles')
            archive(path,target)
        recover(failed)
        remaining=failed
    raise RuntimeError('Invalid chroma retry settings')
