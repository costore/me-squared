"""A six-colour description of broad wall illumination for the reference camera alone."""
import numpy as np
import cv2 as cv
from .common import read,write,ROOT
from .practicals import to_linear,to_display
from .feedback import load_rgb


def bases(x,y):
    y0=(1.-y)**2
    y1=2.*y*(1.-y)
    y2=y*y
    return np.stack([(1.-x)*y0,x*y0,(1.-x)*y1,x*y1,(1.-x)*y2,x*y2],axis=-1)


def estimate(matrix,radiance,penalty,k):
    median=np.median(radiance,axis=0)
    weight=np.ones((len(radiance),1))
    ridge=penalty*len(radiance)
    for _ in range(12):
        prior=matrix.T@(matrix*weight)+np.eye(6)*ridge
        solution=np.linalg.solve(prior,matrix.T@(radiance*weight)+ridge*median)
        distance=np.mean((matrix@solution-radiance)**2,1,keepdims=True)
        weight=k*k/(k*k+distance)
    return np.clip(solution,.004,1.24)


def samples(view,opt):
    u=view['row']['face_width_px']/710.
    bg=(view['seg']==0).astype('u1')
    dist=cv.distanceTransform(bg,cv.DIST_L2,3)
    h,w=bg.shape
    y,x=np.nonzero(dist>u*opt['border_px'])
    # Ignore outer furniture, JPEG borders and foreground clothing.
    margin=(x>.033*w)&(x<.97*w)&(y>.025*h)&(y<.922*h)
    x,y=x[margin],y[margin]
    keep=((x//opt['block']+4*(y//opt['block']))%7==2)
    return x,y,bases((x+.5)/w,1.-(y+.5)/h),keep


def proposal(parent,folder,cfg,view):
    """Estimate six linear colours of the wall from clean background blocks. No texture, silhouette or image plane in the studio."""
    opt=read(ROOT/'configs/backdrop.json')
    cam=cfg['camera']
    x,y,design,hold=samples(view,opt)
    if hold.sum()<96 or len(hold)<896:
        raise ValueError('No background area in the input')
    ref=view['rgb'][y,x].astype('f')/255.
    radiance=to_linear(ref,cam['gamma'],cam['exposure'])
    coeff=estimate(design[~hold],radiance[~hold],opt['damping'],opt['robust'])
    candidate=to_display(design@coeff,cam['gamma'],cam['exposure'])
    cfg['optical_scene']['wall']=dict(coefficients=coeff)
    cfg['quality']=opt['samples']
    return dict(coefficients=coeff,options=opt,guard=int(hold.sum()),training=int((~hold).sum()),
                mean_abs_predicted=np.mean(abs(candidate[hold]-ref[hold])))


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    opt=read(folder/'changes.json')['updates']['options']
    x,y,_,hold=samples(view,opt)
    x,y=x[hold],y[hold]
    target=view['rgb'][y,x].astype('f')/255.
    def score(place):
        rendered=load_rgb(place/'matched.png',view['rgb'].shape[1::-1])
        return np.median(np.abs(rendered[y,x]-target))
    values=[score(p) for p in [parent,folder]]
    return values[1]<values[0],dict(median_abs_srgb=values,samples=len(x))
