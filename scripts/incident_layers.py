"""Separate measured light paths with a common Cycles camera and common samples."""
import os
import numpy as np
from .common import CP,ROOT,read,write,digest

WORK=CP/'feedback'
OPT=read(ROOT/'configs/incident-layers.json')


def assignments(lamps):
    keys={f'Key{i:02d}':('WORLD' if lamp['position'] is None else f'Recovered • {i:02d}')
               for i,lamp in enumerate(lamps)}
    if list(keys.values()).count('WORLD')!=1:
        raise ValueError('Ambiguous ambient illumination')
    keys['Fixed']=None
    return keys


def relight(observed,field,weights):
    if (field.shape[:-1]!=observed.shape or weights.shape!=(field.shape[-1],3) or
             np.min(weights)<0. or not np.isfinite(weights).all()):
        raise ValueError('Invalid optical gain')
    return observed+np.einsum('...ci,ic->...c',field,weights-1.)


def accounting(combined,sources,tolerance=OPT['sum_tolerance']):
    total=np.zeros_like(combined)
    energies=[]
    for term in sources:
        if term.shape!=combined.shape or not np.isfinite(term).all():
            raise ValueError('Corrupt Cycles light group')
        total+=term
        energies.append(term.mean((0,1)))
    diff=abs(total-combined)
    relative=diff.mean()/max(combined.mean(),1.e-8)
    if not np.isfinite(relative) or relative>tolerance or combined.mean()<.0001:
        raise ValueError('Unaccounted light paths: '+str(relative))
    return dict(relative_mae=relative,maximum=diff.max(),power=energies)


def pixels(path):
    os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
    import cv2 as cv
    x=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if x is None or x.ndim!=3 or x.shape[2]!=3 or x.dtype!=np.float32:
        raise ValueError('Not a linear RGB plate '+str(path))
    return x[:,:,::-1].copy()


def capture(parent,lab,view,opt=OPT):
    from .runtime import blender
    scene=parent/'portrait.blend'
    lights=read(parent/'params.json')['light']['calibrated']
    spec=dict(source=digest(scene),settings=opt,sources=assignments(lights),original=lights)
    doc=lab/'spec.json'
    if doc.exists() and read(doc)!=spec:
        raise ValueError('Radiometric scene changed')
    if not doc.exists():
        write(doc,spec)
    finish=lab/'groups.json'
    if not finish.exists():
        blender('Reference light groups','probe_layers',lab,file=scene,log=lab/'cycles.log')
    receipt=read(finish)
    if (receipt['spec']!=digest(doc) or list(receipt['channels'])!=['Combined',*spec['sources']] or
            any(digest(lab/(key+'.exr'))!=value for key,value in receipt['channels'].items())):
        raise ValueError('Unexpected light group')
    stats=accounting(pixels(lab/'Combined.exr'),
        (pixels(lab/(k+'.exr')) for k in spec['sources']),opt['sum_tolerance'])
    write(lab/'sum.json',stats)
    return stats
