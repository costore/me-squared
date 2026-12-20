"""Secondary portrait light below the optical axis, with separate glare constraints."""
import copy
import numpy as np
from .common import ROOT,read

OPT=read(ROOT/'configs/rebound.json')


def verify(settings):
    if not (5.<=settings['clamp']<=75. and 0.<=settings['glossy']<=1.):
        raise ValueError('Invalid specular transport parameters')


def valid(panel,power):
    a,b,h=panel['location']
    w,v=panel['size']
    shape=panel.get('shape','RECTANGLE')
    if shape not in ('RECTANGLE','ELLIPSE'):
        return False
    area=w*v*(np.pi/4. if shape=='ELLIPSE' else 1.)
    return (abs(a)<.91 and -1.1<=b<=-.42 and -.5<=h<-.22 and
            .032<=min(w,v)<=max(w,v)<.135 and .03<power<1.52 and power/area<425.)


def positions(paths,opt=OPT):
    from . import studio_reflex as sr
    return sr.candidates(paths,dict(sr.OPT,**opt['scan']))


def trials(rows,panels,opt=OPT):
    styles=[]
    verify(opt['transport'])
    for i,(k,j,main,rho,fill,ev) in enumerate(opt['styles']):
        if k>len(rows) or j>=len(panels) or not valid(panels[j],rho):
            continue
        src=rows[k-1]
        panel=panels[j]
        record=copy.deepcopy(src)
        record['name']='rebound_%02d'%(i+1)
        record['eyelight']['power']*=main
        record['lights']['Bounce'][2]*=fill
        record['exposure']+=ev
        record['companion']=dict(location=panel['location'],size=panel['size'],power=rho,color=opt['tint'])
        record['transport']=opt['transport']
        if i+1 in opt.get('ellipse',[]):
            record['companion']['shape']='ELLIPSE'
            if not valid(record['companion'],rho):
                continue
            record['eyelight']['shape']='ELLIPSE'
        if record['eyelight']['power']+rho<2.5:
            styles.append(record)
    return styles
