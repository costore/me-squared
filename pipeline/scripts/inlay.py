"""Correct the angular distribution of reflected light along the metal eyewire."""
import numpy as np
from .common import CP,ROOT,read
from .feedback import WORK,load_rgb
from .bevel import profile,observations


def solve(old,new,goal,normal,profile):
    from scipy.ndimage import gaussian_filter1d
    prior=np.interp(normal[:,1],[-1.,0.,1.],np.asarray(profile)[[0,2,1]])
    d=new-old
    residual=goal-old
    t=np.linspace(-10.,10.,d.shape[1])
    w=np.exp(-((t-2.71)/3.23)**4)[None]
    weight=w/(1.+((new-goal)/.42)**2)**.5
    response=np.sum(weight*residual*d,1)
    strength=np.sum(weight*d*d,1)
    # Smooth periodically to retain a manufacturable section rather than
    # fitting individual pixels of the photograph on the surface.
    periodic=lambda x: gaussian_filter1d(x,3.24,mode='wrap')
    amount=(periodic(response)+.27*periodic(prior))/(periodic(strength)+.27)
    smooth=np.clip(periodic(amount),.061,1.058)
    return np.clip(.77*smooth+.23*periodic(prior),.062,1.14)


def proposal(parent,folder,cfg,view):
    """Retain the lower lens-seat reflection while reducing the inferred width where upper-wire brightness overshoots the photo."""
    import cv2 as cv
    from shutil import copyfile
    from .regions import smooth
    settings=read(ROOT/'configs/inlay.json')
    source=WORK/'p49_bevel'
    original=WORK/read(source/'changes.json')['parent']
    spec=read(source/'params.json')['optical_scene']['bevel']
    target,base,cam,px=observations(view,original)
    image=cv.cvtColor(load_rgb(source/'matched.png',target.shape[1::-1]),cv.COLOR_RGB2GRAY)
    masks=[]
    for rim in np.load(original/'optics.npz')['rims']:
        q,n,_=profile(target,rim,cam,px)
        a=profile(base,rim,cam,px)[0]
        b=profile(image,rim,cam,px)[0]
        alpha=solve(a,b,q,n,settings['profile'])
        # A continuous top lip supports the lens. Only the exposed surface of
        # the retaining groove widens with the lower arc.
        w=spec['width_mm']*alpha
        masks.append(np.maximum(w,settings['width_floor_mm']))
    widths=np.array(masks)
    spec.update({k:settings[k] for k in ['polish','slope','metallization','insert','paint']})
    spec['gauge']=widths
    cfg['optical_scene']['bevel']=spec
    cfg['quality']=settings['samples']
    copyfile(source/'optics.npz',folder/'optics.npz')
    return dict(settings=settings,parent_basis=[original.name,source.name],
             quantiles_mm=np.percentile(widths,[0,5,25,50,75,95,100]))


def criterion(parent,folder,before,after):
    from .bevel import criterion as evaluate
    ok,diag=evaluate(parent,folder,before,after)
    return ok,diag
