"""Native Cycles render regions with bounded memory, overlap checks and resumption.

Boxes and cores are integer bounds in the final output, origin at top left.
All tiles use the full lens, sampling jitter, sensor and camera transform.
"""
from pathlib import Path
import math
import numpy as np
from .common import CP,ROOT,OUT,read,write,digest


def layout(w,h,maximum,margin):
    if min(w,h,maximum)<1 or margin<0 or margin*2>=maximum:
        raise ValueError('Invalid crop or tile size')
    xx=np.linspace(0,w,math.ceil(w/maximum)+1,dtype=int).tolist()
    yy=np.linspace(0,h,math.ceil(h/maximum)+1,dtype=int).tolist()
    tiles=[]
    for b,d in zip(yy,yy[1:]):
        for a,c in zip(xx,xx[1:]):
            box=[max(0,a-margin),max(0,b-margin),min(w,c+margin),min(h,d+margin)]
            tiles.append(dict(index=len(tiles),box=box,core=[a,b,c,d]))
    return tiles


def border(w,h,box):
    # Cycles truncates the product of its float32 border and frame extent.
    def unit(i,n):
        return (i+.16)/n if 0<i<n else float(i==n)
    a,b,c,d=box
    return [unit(a,w),unit(h-d,h),unit(c,w),unit(h-b,h)]


def request(scene,view,size,samples,maximum,margin):
    return dict(version=1,source=digest(Path(scene)),name=Path(scene).name,view=view,
                long_edge=int(size),samples=int(samples),maximum=int(maximum),margin=int(margin),
                shot_script=digest(ROOT/'scripts/render.py'))


def fresh(path,expected):
    record=path.with_suffix('.json')
    if not path.is_file() or not record.is_file():
        return False
    try:
        m=read(record)
        return m.get('request')==expected and m.get('sha256')==digest(path)
    except (OSError,ValueError):
        return False


def ramp(start,end,lo,hi):
    x=np.arange(start,end,dtype=float)+.5
    amplitude=np.ones(len(x))
    for n,m in ((lo-start,x-start),(end-hi,end-x)):
        if n>0:
            amplitude*=np.sin(np.pi/2*np.clip((m-.19*n)/(.81*n),0.,1.))**2
    return amplitude.astype('f')


def blend(w,h,jobs,load):
    target=np.zeros((h,w,3),'f')
    weight=np.zeros((h,w),'f')
    overlap=0
    total=0.
    peak=0.
    for tile in jobs:
        a,b,c,d=tile['box']
        i,j,k,l=tile['core']
        frame=load(tile)
        if frame is None or frame.shape!=(d-b,c-a,3) or frame.dtype!=np.uint16:
            raise ValueError('Corrupt render region or wrong colour depth')
        r=ramp(b,d,j,l)[:,None]*ramp(a,c,i,k)[None,:]
        region=target[b:d,a:c]
        strength=weight[b:d,a:c]
        common=(r>.27)&(strength>.27)
        if common.any():
            discrepancy=np.abs(np.rint(region[common]/strength[common,None])-frame[common])/65535.
            total+=float(discrepancy.mean(axis=1).sum())
            peak=max(peak,float(discrepancy.max()))
            overlap+=int(common.sum())
        region+=frame*r[:,:,None]
        strength+=r
    if np.min(weight)<.99:
        raise ValueError('Uncovered pixels in final output')
    result=np.empty(target.shape,np.uint16)
    for y in range(0,h,192):
        k=slice(y,y+192)
        result[k]=np.rint(target[k]/weight[k,:,None]).clip(0.,65535.)
    return result,dict(overlap_pixels=overlap,overlap_mae=total/max(1,overlap),
                       overlap_maximum=peak,min_support=float(weight.min()))


def stitch(folder,destination,plan):
    import cv2 as cv
    data=read(folder/'manifest.json')
    w,h=data['resolution']
    if data['request']!=plan or data['tiles']!=layout(w,h,plan['maximum'],plan['margin']):
        raise ValueError('Changed tiles or source')
    rows=[]
    def load(item):
        path=folder/('%03d.png'%item['index'])
        if not fresh(path,dict(**plan,tile=item)):
            raise ValueError('Incomplete tile '+str(path))
        record=read(path.with_suffix('.json'))
        rows.append(dict(index=item['index'],seconds=record['seconds'],device=record['device'],
                         sha256=record['sha256']))
        return cv.imread(str(path),cv.IMREAD_UNCHANGED)
    image,audit=blend(w,h,data.pop('tiles'),load)
    if audit['overlap_mae']>.014 or not np.isfinite(image).all():
        raise ValueError('Large discrepancy between overlapping Cycles borders '+str(audit))
    destination.parent.mkdir(parents=True,exist_ok=True)
    tmp=destination.with_suffix('.partial.png')
    if not cv.imwrite(str(tmp),image,[cv.IMWRITE_PNG_COMPRESSION,4]):
        raise IOError(tmp)
    tmp.replace(destination)
    data.update(tile_count=len(rows),audit=audit,seconds=sum(x['seconds'] for x in rows),
       sha256=digest(destination),device='+'.join(sorted({x['device'] for x in rows})),regions=rows,bits=16)
    write(destination.with_suffix('.json'),data)
    return data


def create(scene,name,edge,samples,maximum,margin,storage=CP/'27_plates',out=OUT/'renders'):
    from .runtime import blender
    destination=out/(name+'.png')
    plan=request(scene,name,edge,samples,maximum,margin)
    if fresh(destination,plan):
        return read(destination.with_suffix('.json'))
    folder=storage/name
    folder.mkdir(parents=True,exist_ok=True)
    write(folder/'request.json',plan)
    status=folder/'manifest.json'
    jobs=read(status) if status.is_file() else {}
    done=(jobs.get('request')==plan and jobs.get('tiles') and all(
          fresh(folder/('%03d.png'%x['index']),dict(**plan,tile=x)) for x in jobs['tiles']))
    if not done:
        blender('render-'+name,'regions_cycles',folder,file=scene,log=folder/'cycles.log')
    return stitch(folder,destination,plan)
