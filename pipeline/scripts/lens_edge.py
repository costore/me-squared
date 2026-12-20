"""Test for the reflection of a rectangular lamp in registered front and bare renders."""
import numpy as np
import cv2 as cv
from .common import ROOT,read

OPT=read(ROOT/'configs/lens-edge.json')


def candidate(lens,bare,mask,w,opt):
    """Look for a consistent step across a line, even if split by a skin fold."""
    sigma=max(.7,w*opt['smooth'])
    lit=cv.GaussianBlur(lens,(0,0),sigma)
    ref=cv.GaussianBlur(bare,(0,0),sigma)
    h=mask.shape[0]
    length=2*int(np.ceil(w*opt['min_length']*.5))+1
    radius=max(2,round(opt['sample_width']*w))
    # Exclude the spectacle rim and suppress hard features on the naked face.
    interior=cv.distanceTransform(mask.astype('u1'),cv.DIST_L2,5)>w*opt['margin']
    size=2*(radius+max(2,round(.009*w)))+1
    k=cv.getStructuringElement(cv.MORPH_ELLIPSE,(size,size))
    span=cv.dilate(ref,k)-cv.erode(ref,k)
    weight=np.clip((ref-opt['floor'])/.112,0,1)*np.clip((opt['range']-span)/(opt['range']*.67),0,1)
    raw=np.stack([lit-ref,lit,weight,interior],axis=2).astype('f')
    best=0.
    ab=[]
    for angle in np.linspace(0.,180.,opt['probes'],endpoint=False):
        m=cv.getRotationMatrix2D((w*.5,h*.5),float(angle),1.)
        field=cv.warpAffine(raw,m,(w,h),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
        z=field[:,:,0]*.91+field[:,:,1]*.09
        def slope(d):
            return np.roll(z,d,axis=1)-np.roll(z,-d,axis=1)
        near=slope(radius)
        far=slope(radius*2)
        sign=np.sign(near)
        plateau=np.minimum(np.abs(near)*1.55-.55*far*sign,1.24*far*sign)
        contrast=sign*np.maximum(0.,plateau)
        power=np.clip(contrast,-.127,.127)*field[:,:,2]
        block=np.stack([power,power**2,field[:,:,3]],axis=2)
        moments=cv.boxFilter(block,-1,(1,length),borderType=cv.BORDER_CONSTANT)
        dev=np.sqrt(np.maximum(0.,moments[:,:,1]-moments[:,:,0]**2))
        score=(np.abs(moments[:,:,0])-.23*dev)*(moments[:,:,2]>.965)
        score[:,:radius*2+1]=0.
        score[:,-radius*2-1:]=0.
        _,value,_,(x,y)=cv.minMaxLoc(score)
        if value>best:
            best=float(value)
            line=np.array([[x,y-length*.5,1.],[x,y+length*.5,1.]])
            ab=(line@cv.invertAffineTransform(m).T).tolist()
    cost=min(opt['cap'],max(0.,best-opt['threshold'])*opt['penalty'])
    return dict(cost=cost,length=float(length/w) if ab else 0.,score=best,segment=ab)


def assess(lens,bare,masks,opt=OPT):
    if (lens.ndim!=3 or lens.shape!=bare.shape or lens.shape[2]!=3 or masks.shape!=(2,*lens.shape[:2])
            or masks.dtype!=bool or not np.isfinite(lens).all() or not np.isfinite(bare).all()
            or any(np.min(x)<0 or np.max(x)>1.001 for x in (lens,bare))):
        raise ValueError('Expected a pair of registered 0–1 images')
    coeff=np.array([.27,.64,.09],'f')
    front=lens.astype('f')@coeff
    naked=bare.astype('f')@coeff
    sides=[]
    for mask in masks:
        x,y,w,h=cv.boundingRect(mask.astype('u1'))
        if mask.sum()<200 or w<19:
            raise ValueError('Missing lens support')
        area=np.s_[y:y+h,x:x+w]
        line=candidate(front[area],naked[area],mask[area],w,opt)
        if line['segment']:
            line['segment']=(np.array(line['segment'])+[x,y]).tolist()
        sides.append(line)
    return dict(cost=max(v['cost'] for v in sides),sides=sides)
