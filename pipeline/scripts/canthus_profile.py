"""Inspect and soften a pinched transition of the existing medial conjunctiva."""
import numpy as np
from .common import ROOT,read
from . import duct
OPT=read(ROOT/'configs/canthus-profile.json')


def shape(points,setting):
    dz,center,radius,dome=setting
    if (points.shape!=(24,14,3) or not 0.<=dz<=.25 or not .28<center<.48 or
          not .075<radius<.19 or not 0.<=dome<.12 or not np.isfinite(points).all()):
        raise ValueError('Invalid medial fold displacement')
    u,v=np.meshgrid(np.linspace(0.,1.,24),np.linspace(-1.,1.,14),indexing='ij')
    flex=duct.fade((u-.084)/.151)*duct.fade((.886-u)/.23)*np.maximum(0.,1.-v*v)**1.12
    raised=np.exp(-.5*((u-center+.016*v-.012*np.sin(3.*v))/radius)**2)
    reduced=np.exp(-.5*((u-.63-.014*v)/.127)**2)
    result=points.astype('d').copy()
    result[...,2]+=flex*(dz*raised-dome*reduced)
    return result


def reading(mask,scale):
    """Measure the channel between sclera and caruncle in the actual projected tissue mask."""
    if mask.ndim!=2 or scale<8. or not mask.any():
        raise ValueError('Insufficiently sampled surface')
    state=duct.continuation(mask,scale)
    width=mask.sum(0).astype('d')/scale
    idx=np.flatnonzero(width>0.)
    if len(idx)<scale:
        raise ValueError('Insufficient medial span')
    span=width[idx[0]:idx[-1]+1]
    box=max(1,round(scale*.085))
    kernel=np.arange(1,box+2,dtype=float)
    kernel=np.r_[kernel,kernel[-2::-1]]
    line=np.convolve(np.pad(span,box,mode='edge'),kernel/kernel.sum(),mode='valid')
    t=np.linspace(0.,1.,len(line))
    low=(t>.265)&(t<.575)
    a=np.max(line[(t>.05)&(t<.32)])
    b=np.max(line[(t>.55)&(t<.88)])
    notch=float(np.min(line[low]))
    collar=max(1.e-6,min(a,b))
    ratio=notch/collar
    joined=bool(state['regions']==1 and np.all(span[low]>0.))
    return dict(connected=joined,throat_mm=notch,left_mm=float(a),right_mm=float(b),
        area_mm2=float(mask.sum()/scale**2),pinch=float(max(0.,1.-ratio)),
        center=float(t[low][np.argmin(line[low])]),length_mm=float(len(span)/scale))


def permitted(prev,test,opt=OPT):
    checks=opt['checks']
    if len(prev)!=len(test) or not prev:
        return False
    for a,b in zip(prev,test,strict=True):
        ratio=b['area_mm2']/a['area_mm2']
        if (not b['connected'] or not checks['min_area']<ratio<checks['max_area'] or
            b['pinch']>a['pinch']*checks['max_pinch']+.003 or b['throat_mm']<a['throat_mm']-.018):
            return False
    return bool(np.mean([v['pinch'] for v in test])<checks['gain']*np.mean([v['pinch'] for v in prev]))
