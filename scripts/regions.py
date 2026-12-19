"""In-frame masks for photo evidence. Never symmetrize left and right."""
import numpy as np
import cv2 as cv
from scipy.interpolate import CubicSpline


def linear(rgb):
    return np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)


def srgb(rgb):
    a=np.maximum(rgb,0)
    return np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)


def smooth(x):
    x=np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def blur(img,s):
    if s<=0:
        return img
    if s>9 and min(img.shape[:2])>64:
        k=max(2,round(s/5))
        small=cv.resize(img,None,fx=1/k,fy=1/k,interpolation=cv.INTER_AREA)
        result=cv.resize(cv.GaussianBlur(small,(0,0),s/k),img.shape[1::-1],interpolation=cv.INTER_LINEAR)
    else:
        result=cv.GaussianBlur(img,(0,0),s)
    return result.reshape(img.shape)


def curve(path,n=256,loop=True,extra=None):
    p=np.asarray(path,float)
    length=p.copy()
    if extra is not None:
        p=np.column_stack([p,extra])
    if loop:
        p=np.vstack([p,p[0]])
        length=np.vstack([length,length[0]])
    t=np.r_[0.,np.linalg.norm(np.diff(length,axis=0),axis=1).cumsum()]
    keep=np.r_[True,np.diff(t)>1.e-7]
    sp=CubicSpline(t[keep],p[keep],bc_type='periodic' if loop else 'natural')
    return sp(np.linspace(0,t[-1],n,endpoint=not loop))


def stroke(shape,path,width=1,loop=False,fill=False):
    m=np.zeros(shape[:2],np.uint8)
    p=np.rint(curve(path,loop=loop)).astype(np.int32)
    if fill:
        cv.fillPoly(m,[p],255,cv.LINE_AA)
    else:
        cv.polylines(m,[p],loop,255,max(1,round(width)),cv.LINE_AA)
    return m.astype(np.float32)/255.


def inflate(mask,radius):
    k=2*max(0,round(radius))+1
    return cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k)))


def local_mask(shape,paths,width=1,loop=False,fill=False):
    out=np.zeros(shape[:2],np.float32)
    for p in paths:
        out=np.maximum(out,stroke(shape,p,width,loop,fill))
    return out


def masks(view):
    p=view['pts'][:,:2]
    h,w=view['rgb'].shape[:2]
    size=(h,w)
    ann=view['ann']
    scale=view['row']['face_width_px']/710
    eyes=ann.get('eyelids', [p[[33,160,159,158,133,154,153,145,144,163]],
                             p[[362,385,386,387,263,390,373,374,380,381]]])
    eyelids=local_mask(size,eyes,loop=True,fill=True)
    if 'lip_upper' in ann:
        lips=ann['lip_upper'][:-1]+ann['lip_lower'][::-1][:-1]
    else:
        lips=p[[61,40,37,0,267,270,291,321,314,17,84,91]]
    lip=blur(stroke(size,lips,loop=True,fill=True),3*scale)
    holes=local_mask(size,ann.get('nostrils',
        [p[[59,239,242,60,75]],p[[289,459,462,290,305]]]),loop=True,fill=True)
    eyebrows=ann.get('brows',[p[[46,53,52,65,55]],p[[285,295,282,283,276]]])
    brow=np.zeros(size,np.uint8)
    for i,arc in enumerate(eyebrows):
        widths=ann['brow_widths'][i] if 'brow_widths' in ann else np.full(len(arc),18*scale)
        for x,y,r in curve(arc,128,False,extra=widths):
            cv.circle(brow,(round(x),round(y)),int(max(1,r)),255,-1)
    brow=blur(brow.astype(np.float32)/255.,5*scale)
    if 'frames' in ann:
        frame=local_mask(size,ann['frames'],14*scale,True)
        frame=np.maximum(frame,stroke(size,ann['bridge'],17*scale))
        frame=np.maximum(frame,local_mask(size,ann['hinges'],24*scale))
        for pad in ann['pads']:
            frame=np.maximum(frame,stroke(size,pad,17*scale))
            frame=np.maximum(frame,stroke(size,pad,loop=True,fill=True))
    else:
        frame=inflate((view['seg']==5).astype(np.float32),2*scale)
    face=(view['seg']==3).astype(np.float32)
    skull=(view['seg']==1).astype(np.float32)
    if 'hairline' in ann:
        hair_path=ann['hairline']+[[w*.79,50],[w*.25,50]]
        skull=stroke(size,hair_path,loop=True,fill=True)*np.isin(view['seg'],[1,3])
    return dict(eyes=eyelids,nostrils=holes,lip=lip,frame=frame,brow=brow,
                skin=face,scalp=skull)


def safe_skin(ms,scale=1.):
    exclude=np.maximum.reduce([ms[k] for k in ('eyes','nostrils','lip','frame','brow','scalp')])
    return blur(ms['skin']*(1-inflate(exclude,5*scale)),6*scale)
