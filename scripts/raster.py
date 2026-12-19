"""A local, deterministic triangle z-buffer for visibility, UV baking and audits."""
import numpy as np
import cv2 as cv
from numba import njit


@njit(cache=True)
def _raster(xy,tri,z,w,h,perspective):
    depths=np.full((h,w),1.e12,np.float32)
    which=np.full((h,w),-1,np.int32)
    bary=np.zeros((h,w,3),np.float32)
    for i in range(tri.shape[0]):
        a,b,c=tri[i]
        ax,ay=xy[a]
        bx,by=xy[b]
        cx,cy=xy[c]
        lo=max(0,int(np.ceil(min(ax,bx,cx))))
        hi=min(w-1,int(np.floor(max(ax,bx,cx))))
        top=max(0,int(np.ceil(min(ay,by,cy))))
        bot=min(h-1,int(np.floor(max(ay,by,cy))))
        if lo>hi or top>bot:
            continue
        det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        if abs(det)<1.e-10:
            continue
        for y in range(top,bot+1):
            for x in range(lo,hi+1):
                u=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/det
                v=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/det
                r=1.-u-v
                if u < -1.e-6 or v < -1.e-6 or r < -1.e-6:
                    continue
                if perspective:
                    u/=z[a]
                    v/=z[b]
                    r/=z[c]
                    d=1./(u+v+r)
                    u*=d
                    v*=d
                    r*=d
                else:
                    d=u*z[a]+v*z[b]+r*z[c]
                if d<depths[y,x]:
                    which[y,x]=i
                    depths[y,x]=d
                    bary[y,x,0]=u
                    bary[y,x,1]=v
                    bary[y,x,2]=r
    return depths,which,bary


def rasterize(xy,tri,z,w,h,perspective=False):
    return _raster(np.ascontiguousarray(xy,float),np.ascontiguousarray(tri,np.int32),
                   np.ascontiguousarray(z,float),w,h,perspective)


@njit(cache=True)
def _interp(v,tri,which,bary):
    h,w=which.shape
    value=np.zeros((h,w,v.shape[1]),np.float32)
    for y in range(h):
        for x in range(w):
            f=which[y,x]
            if f<0:
                continue
            for c in range(v.shape[1]):
                for n in range(3):
                    value[y,x,c]+=v[tri[f,n],c]*bary[y,x,n]
    return value


def interpolate(v,tri,which,bary):
    return _interp(np.ascontiguousarray(v,np.float32),np.ascontiguousarray(tri,np.int32),
                   which,bary)


def sample(img,xy,interp=cv.INTER_LINEAR):
    """Sample images at arbitrarily many pixel coordinates. Avoid OpenCV 32k limit."""
    coords=np.ascontiguousarray(xy,dtype=np.float32).reshape(-1,2)
    shape=(*xy.shape[:-1],*img.shape[2:])
    width=min(4096,len(coords))
    if not len(coords):
        return np.empty(shape,dtype=img.dtype)
    out = np.empty((len(coords),*img.shape[2:]),dtype=img.dtype)
    n=len(coords)//width*width
    for i,j,k in ((0,n,width),(n,len(coords),1)):
        if i==j:
            continue
        points=coords[i:j].reshape(-1,k,2)
        out[i:j]=cv.remap(img,points,None,interp,borderMode=cv.BORDER_REPLICATE).reshape(out[i:j].shape)
    return out.reshape(shape)
