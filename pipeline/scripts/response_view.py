"""Offline display of measured view-matched renders with signed differences in PNG code values."""
import json
import os
from pathlib import Path
from urllib.parse import quote
import numpy as np
import cv2 as cv
from .common import ROOT,REPORT,CP,digest,read,write


def map_changes(a,b):
    """16-bit BGR PNG to an annotated signed diagnostic, neutral at zero, clipped at ±4."""
    if a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3 or a.dtype!=np.uint16 or b.dtype!=np.uint16:
        raise ValueError('Expected matched 16-bit BGR renders')
    diff=np.empty(a.shape[:2],dtype='f')
    for y in range(0,len(a),256):
        rows=slice(y,y+256)
        diff[rows]=(b[rows].astype('f')-a[rows].astype('f'))@np.array([.0722,.7152,.2126],dtype='f')/257.
    stats=dict(mean_code=float(diff.mean(dtype=np.float64)),median_code=float(np.median(diff)),
               increased=float(np.mean(diff>.5)),decreased=float(np.mean(diff<-.5)),
               absolute_p95=float(np.percentile(np.abs(diff),95)))
    image=np.empty_like(a,dtype=np.uint8)
    for y in range(0,len(diff),256):
        rows=slice(y,y+256)
        raw=diff[rows,:,None]
        mix=np.minimum(1.,abs(raw)*.25)
        image[rows]=np.rint((1.-mix)*[36,30,23]+mix*np.where(raw>0,[61,164,249],[228,190,63]))
    return stats,image


def local_link(path,dest,expected,root=ROOT):
    path=path.resolve()
    if (not path.is_relative_to(root) or not path.is_file() or path.stat().st_size==0
            or digest(path)!=expected):
        raise ValueError('Unregistered image, project or evaluation')
    return quote(os.path.relpath(path,dest))


def build(report,dest):
    from .analyze_photos import selected
    cv.setNumThreads(4)
    dest.mkdir(exist_ok=True,parents=True)
    data=read(report)
    photo=selected()[0]['row']
    item=ROOT/photo['file']
    data['photo_url']=local_link(item,dest,data['photo']['photo'])
    data['index_url']=local_link(report,dest,digest(report))
    data['maps']={}
    data['paths']={}
    for key in data['order']:
        if not key.isidentifier():
            raise ValueError('Invalid branch label')
        rec=data['source'][key]
        links={}
        for tag in ('native','original','corrected'):
            proof=rec[tag]
            links[tag]=local_link(ROOT/proof['image'],dest,proof['frame'])
            links[tag+'_scene']=local_link(ROOT/proof['scene'],dest,proof['sha'])
        a,b=[cv.imread(str(ROOT/rec[name]['image']),cv.IMREAD_UNCHANGED)
                         for name in ('original','corrected')]
        stats,diagnostic=map_changes(a,b)
        path=dest/(key+'-delta.png')
        if not cv.imwrite(str(path),diagnostic,[cv.IMWRITE_PNG_COMPRESSION,3]):
            raise RuntimeError('Cannot store signed differences')
        stats['sha']=digest(path)
        links['diagnostic']=local_link(path,dest,stats['sha'])
        data['paths'][key]=links
        data['maps'][key]=stats
    write(dest/'readings.json',data)
    write_page(data,dest)


def write_page(data,dest):
    raw=(ROOT/'scripts/response_view.html').read_text()
    if raw.count('@@RECORD@@')!=1:
        raise ValueError('Unexpected comparison template')
    page=raw.replace('@@RECORD@@',json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<','\\u003c'))
    (dest/'index.html').write_text(page)


if __name__=='__main__':
    build(CP/'rehearsal/branch-review/response/comparison.json',REPORT/'studies/response')
