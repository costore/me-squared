"""Change embedded shaft depth along each camera ray without a systematic silhouette shift."""
import numpy as np
from .common import CP,ROOT,read
from . import falloff
WORK=CP/'feedback'
OPT={**falloff.OPT,**read(ROOT/'configs/swept-hair.json')}


def follow(origin,p,gain,limit):
    """Solve for the nearest ray depth yielding the desired projected chord in the profile."""
    if not np.isfinite(gain).all() or not 0.<limit<2.:
        raise ValueError('Invalid brush controls')
    ray=p-origin
    ray/=np.maximum(np.linalg.norm(ray,axis=2,keepdims=True),1.e-9)
    tip=p[:,-1]-p[:,0]
    axis=ray[:,-1,1:]
    a=np.sum(axis**2,axis=1)
    b=np.sum(tip[:,1:]*axis,axis=1)
    c=np.sum(tip[:,1:]**2,axis=1)*(1.-np.exp(2.*gain))
    h=np.sqrt(np.maximum(0.,b*b-a*c))
    shift=(-b+np.where(b>=0.,h,-h))/np.maximum(1.e-6,a)
    # The grazing solution is unstable on vertical, partially hidden shafts.
    # Fade it before the tangency instead of turning the hair forward.
    shift=np.clip(shift,-limit,limit)*np.clip(abs(b)/.21,0.,1.)
    shift=np.where(abs(gain)<1.e-8,0.,shift)
    t=np.linspace(0.,1.,p.shape[1])
    return (p+ray*(shift[:,None,None]*t[None,:,None])).astype(p.dtype)


def modify(p,r,gain,photo,mode,opt=OPT):
    from .camera import Camera
    camera=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    down,up,width,weight=mode
    field=gain*np.where(gain>0.,up,down)
    q=follow(camera.origin,p,field*(1.-width),opt['step_mm'])
    if np.max(abs(camera.project(q)-camera.project(p)))>.0003:
        raise ValueError('Hair comb drifted from registered rays')
    thick=field*width+photo*weight
    radius=np.clip(r[:,0]*np.exp(thick),*opt['width_mm'])/r[:,0]
    radius=np.where(abs(thick)<1.e-8,1.,radius)
    return q,r*radius[:,None]


def create(src,lab,view):
    return falloff.create(src,lab,view,OPT,modify)


def study(src,lab,view):
    return falloff.study(src,lab,view,OPT,modify)


def proposal(parent,folder,cfg,view):
    """Solve a new depth at each hair point along its fitted pinhole ray. Preserve the projective centreline, limit thickness changes, and require a smoother side with two validating front exposures."""
    return falloff.proposal(parent,folder,cfg,view,OPT,modify)


def main():
    from .revision import search
    return search('falloff','swept_hair','p196_swept',proposal,falloff.criterion,
              'front face left45 right45 left90 right90',errors=(falloff.Weak,falloff.tc.Weak))


if __name__=='__main__':
    main()
