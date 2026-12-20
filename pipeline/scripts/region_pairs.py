"""Inspect real duplicate Cycles samples near a shared crop edge, before blending."""
import argparse
import numpy as np
import cv2 as cv
from functools import lru_cache
from .common import ROOT,CP,OUT,REPORT,read,digest,write
from .plates import fresh,layout
from . import pixel_audit

OPT=read(ROOT/'configs/region-pairs.json')


def common(first,second,margin):
    # Test only the middle half of a 2*margin overlap, away from denoiser padding.
    w=margin//2
    if w<2:
        raise ValueError('Insufficient shared halo')
    a,b,c,d=first['core']
    u,v,x,y=second['core']
    lo,hi=max(b,v),min(d,y)
    if hi>lo and (c==u or a==x):
        p=max(a,u)
        return (p-w,lo,p+w,hi)
    lo,hi=max(a,u),min(c,x)
    if hi>lo and (d==v or b==y):
        p=max(b,v)
        return (lo,p-w,hi,p+w)
    return None


def difference(a,b):
    if (a.shape!=b.shape or a.dtype!=np.uint16 or b.dtype!=np.uint16 or a.ndim!=3
         or a.shape[-1]!=3 or min(a.shape[:2])<4):
        raise ValueError('Unregistered or invalid RGB16 image')
    diff=(a.astype('f')-b.astype('f'))/257.
    bias=diff.mean((0,1),dtype='d')[::-1]
    lab=lambda frame:cv.cvtColor(frame.astype('f')/65535.,cv.COLOR_BGR2Lab)
    de=lab(a)-lab(b)
    raw=np.linalg.norm(de,axis=-1)
    smooth=np.linalg.norm(cv.GaussianBlur(de,(0,0),OPT['blur_pixels']),axis=-1)
    rec=dict(pixels=raw.size,bias=bias.tolist(),max_channel_bias=float(max(abs(bias))),
            mae=float(abs(diff).mean()),lab_mean=float(raw.mean()),
            lab_p95=float(np.percentile(raw,95)),lab_smoothed_p95=float(np.percentile(smooth,95)))
    rec['passed']=all(rec[k]<=v for k,v in OPT.items() if k!='blur_pixels')
    return rec


def edges(tiles,margin,grab,devices):
    found=[]
    def window(t,where):
        frame=grab(t)
        a,b,c,d=t['box']
        u,v,x,y=where
        if (frame is None or frame.shape!=(d-b,c-a,3) or
               not (a<=u<x<=c and b<=v<y<=d)):
            raise ValueError('Tile bounds do not match the camera')
        return frame[v-b:y-b,u-a:x-a]
    for n,first in enumerate(tiles):
        for k,second in enumerate(tiles[n+1:],n+1):
            box=common(first,second,margin)
            if box:
                stamp=difference(window(first,box),window(second,box))
                found.append(dict(**stamp,tiles=[n,k],box=box,mixed=devices[n]!=devices[k],
                    devices=[devices[n],devices[k]]))
    return found


def camera(view,base=CP/'27_plates',out=OUT/'renders'):
    image=out/(view+'.png')
    folder=base/view
    rec=read(image.with_suffix('.json'))
    manifest=read(folder/'manifest.json')
    plan=rec['request']
    margin=plan['margin']
    tiles=layout(*rec['resolution'],plan['maximum'],margin)
    if (manifest['request']!=plan or manifest['tiles']!=tiles or not fresh(image,plan)
        or len(rec['regions'])!=len(tiles)):
        raise ValueError('Different assembled image')
    @lru_cache(maxsize=14)
    def load(i):
        path=folder/('%03d.png'%i)
        receipt=read(path.with_suffix('.json'))
        region=rec['regions'][i]
        if (not fresh(path,dict(**plan,tile=tiles[i])) or receipt['device']!=region['device']
                or receipt['sha256']!=region['sha256'] or region['index']!=i):
            raise ValueError('Different tile, device or checksum')
        return cv.imread(str(path),cv.IMREAD_UNCHANGED)
    data=edges(tiles,margin,lambda t:load(t['index']),[t['device'] for t in rec['regions']])
    load.cache_clear()
    chroma=pixel_audit.file(image)
    return dict(image=rec['sha256'],receipt=digest(image.with_suffix('.json')),
        mixed=sum(int(row['mixed']) for row in data),edges=data,
        checks=OPT,chroma=chroma,passed=all(row['passed'] for row in data) and chroma['ok'])


def main(views):
    cv.setNumThreads(3)
    dest=REPORT/'studies/region-pairs'
    rejected=[]
    for view in views or [v['view'] for v in read(ROOT/'configs/delivery.json')['stills']]:
        rec=camera(view)
        write(dest/(view+'.json'),rec)
        rows=rec['edges']
        print(view,len(rows),'adjacent',rec['mixed'],'mixed',
            'max strip MAE',max(q['mae'] for q in rows),'passed',rec['passed'],flush=True)
        if not rec['passed']:
            rejected.append(view)
    if rejected:
        raise ValueError('Review required '+str(rejected))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('views',nargs='*')
    main(parser.parse_args().views)
