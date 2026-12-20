"""Comparable Cycles exposures from the same Blender camera on one backend."""
import os
from pathlib import Path
from .common import digest,read,write,ROOT


def check(folder,rows):
    doc=folder/'plan.json'
    plan=read(doc)
    if not rows or len(rows)!=len(plan['trials']):
        raise ValueError('Incomplete quantitative rendering series')
    devices=set()
    for number,w in enumerate(rows):
        if (w['number']!=number or w['plan']!=digest(doc) or w['sha']!=digest(folder/f'{number:03d}.png')
                or w['lens']!=rows[0]['lens'] or w['position']!=rows[0]['position']):
            raise ValueError('Stale or mismatched exposure')
        devices.add(w['device'])
    if devices-{'CPU','GPU'}:
        raise ValueError('Unregistered renderer')
    return len(devices)==1


def series(parent,lab,view,operation,common,trials,rect,seed,samples,forced=False):
    from .runtime import blender
    from .waterline import border
    file=parent/'portrait.blend'
    doc=lab/'plan.json'
    size=list(view['rgb'].shape[1::-1])
    data=dict(model=digest(file),resolution=size,operation=operation,
              common=common,trials=trials,box=rect,border=border(rect,size),
              seed=seed,samples=samples)
    if doc.exists():
        old=read(doc)
        from .common import _plain
        import json
        if old!=json.loads(json.dumps(data,default=_plain)):
            raise ValueError('Optical calibration request changed')
    else:
        write(doc,data)
    status=lab/'series.json'
    if not status.is_file():
        blender('Profile series '+operation,'probe_series',lab,file=file,log=lab/'cycles.log')
    if check(lab,read(status)):
        return lab
    if forced:
        raise ValueError('No same-device exposure pair')
    prev=os.environ.get('PORTRAIT_DEVICE',None)
    try:
        os.environ['PORTRAIT_DEVICE']='CPU'
        return series(parent,lab/'cpu',view,operation,common,trials,rect,seed,samples,True)
    finally:
        if prev is None:
            os.environ.pop('PORTRAIT_DEVICE',None)
        else:
            os.environ['PORTRAIT_DEVICE']=prev
