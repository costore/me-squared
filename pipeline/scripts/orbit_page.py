"""Publish a self-contained frame/decoder comparison next to the delivered MP4."""
import hashlib,json,os,shutil
from pathlib import Path
import numpy as np
from .common import ROOT,read,write,digest
from . import orbit_codec as codec
from . import orbit_continuity as motion

TEMPLATE=ROOT/'scripts/orbit.html'


def html(data):
    title='360° 环绕检查' if data['complete'] else '局部试拍 · 逐帧检查'
    raw=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    payload=raw.replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    return TEMPLATE.read_text(encoding='utf8').replace('%%TITLE%%',title).replace('%%DATA%%',payload)


def sources(frames,film,dest,proof_ids):
    doc=read(film.with_suffix('.json'))
    scene=doc['scene']
    n=doc['frames']
    complete=proof_ids is None
    ids=list(range(n)) if complete else list(proof_ids)
    q=doc['continuity']
    count=scene['count']
    code=doc['encoding']
    if (not 0<n<=count or len(ids)!=n or len(set(ids))!=n or 0 not in ids or
            max(ids)>=count or min(ids)<0 or film.parent!=dest.parent or
            any((j-i)%count!=1 for i,j in zip(ids,ids[1:])) or
            q['expected']!=count or not q['ok'] or doc['sha256']!=digest(film) or
            doc['sha256']!=code['sha'] or not scene['version']):
        raise ValueError('Orbit proof does not match the announced camera track')
    if complete:
        if count!=n:
            raise ValueError('A partial track cannot be presented as a full orbit')
        motion.validate(q,count)
    measured={row['frame']:row for row in q['frames']}
    if set(measured)!={j for _,j,_ in motion.triplets(count,ids)} or len(measured)!=len(q['frames']):
        raise ValueError('Inconsistent motion observations')
    key=code['choice']
    note=frames/'encode'/key/'metrics.json'
    record=read(note)
    if (digest(note)!=code['evidence'][key] or record['sha']!=code['sha'] or
            code['trials'][key]!=record['summary'] or len(record['frames'])!=n):
        raise ValueError('Inconsistent codec audit')
    results=[]
    token=hashlib.sha256()
    for i,j in enumerate(ids):
        f=frames/f'{i:04d}.png'
        x=read(f.with_suffix('.json'))
        sha=digest(f)
        if (x['source_digest']!=scene['source_digest'] or x['version']!=scene['version']
             or x['sha256']!=sha or x['frame']!=j or x['angle_deg']!=360.*j/count
             or x['device'] not in ('CPU','GPU') or x['samples']<1):
            raise ValueError('Different source, camera or frame at '+str(j))
        token.update(sha.encode())
        results.append(dict(id=j,angle=x['angle_deg'],samples=x['samples'],device=x['device'],
              original=sha,motion=measured.get(j),quality=record['frames'][i],
              raw=f'original/{j:04d}.png',decoded=f'decoded/{j:04d}.png'))
    if token.hexdigest()!=record['settings']['source']:
        raise ValueError('Different sequence than the one encoded')
    data=dict(complete=complete,model=scene['version'],source=scene['source_digest'],
              count=n,observed=len(measured),total=count,start=ids.index(0),fps=doc['fps'],
              size=doc['dimensions'],choice=key,codec=code['trials'],frames=results,
              sha=doc['sha256'],clip='../'+film.name,spec=record['settings'])
    return data,record['options']


def publish(frames,film,dest,proof_ids=None):
    import cv2 as cv
    data,opts=sources(frames,film,dest,proof_ids)
    for name in ['original','decoded']:
        (dest/name).mkdir(parents=True,exist_ok=True)
    def store(i,rgb):
        row=data['frames'][i]
        raw=dest/row['raw']
        if not raw.exists() or digest(raw)!=row['original']:
            part=raw.with_suffix('.partial')
            shutil.copyfile(frames/f'{i:04d}.png',part)
            if digest(part)!=row['original']:
                raise ValueError('Incomplete Cycles frame copy')
            os.replace(part,raw)
        path=dest/row['decoded']
        bgr=cv.cvtColor(rgb,cv.COLOR_RGB2BGR)
        prev=cv.imread(str(path),-1) if path.exists() else None
        if prev is None or not np.array_equal(prev,bgr):
            tmp=path.with_suffix('.partial.png')
            if not cv.imwrite(str(tmp),bgr,[cv.IMWRITE_PNG_COMPRESSION,2]):
                raise ValueError('Failed to save unaltered 709 decoder output')
            os.replace(tmp,path)
        row['reopened']=digest(path)
    repeat=codec.decode(frames,film,data['fps'],data['count'],data['size'],opts,store)
    for actual,row in zip(repeat,data['frames'],strict=True):
        if any(not np.isclose(v,row['quality'][k],rtol=1.e-6,atol=1.e-7) for k,v in actual.items()):
            raise ValueError('Decoded H.264 pixels have changed')
    write(dest/'inspection.json',data)
    (dest/'index.html').write_text(html(data),encoding='utf8')
    return data


def verify(frames,film,dest,proof_ids=None):
    expected,_=sources(frames,film,dest,proof_ids)
    for row in expected['frames']:
        if digest(dest/row['raw'])!=row['original']:
            raise ValueError('Untrusted Cycles frame')
        row['reopened']=digest(dest/row['decoded'])
    if (expected!=read(dest/'inspection.json') or
            (dest/'index.html').read_text(encoding='utf8')!=html(expected)):
        raise ValueError('Untrusted playback comparison')
    return expected
