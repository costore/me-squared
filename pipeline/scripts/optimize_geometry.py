"""Fit the apparent silhouette, then refine feature curves and low relief.

The inverse-lighting estimate recovers one gradient component. Its other
component is regularized, not measured. We restrict updates to the visible skin.
"""
import argparse
import numpy as np
from scipy.spatial.distance import cdist
from scipy import fft
import cv2 as cv
from .common import CP, CONFIG
from .face_model import load,normals
from .analyze_photos import selected
from .reconstruct_face import observation,restore,support,contour_fit,save_fit,EXP
from .regions import masks,safe_skin,blur,smooth,curve
from .raster import sample,rasterize


def regularize(v,faces,ids,offset,confidence,radius=16.):
    """Distribute displacement in object space, across eyelids and UV seams.

    A Matérn 3/2 covariance gives continuous first derivatives. Using the
    deformed cage as the interpolation domain also moves embedded tissues.
    """
    good=confidence>0
    if not good.any() or not np.any(offset):
        return v.copy()
    x=v[ids[good]]
    def kernel(p):
        r=cdist(p,x)/radius
        return (1.+r)*np.exp(-r)
    a=kernel(x)
    a.flat[::len(x)+1]+=CONFIG['fit']['stiffness']*.012/np.maximum(.01,confidence[good])**2
    basis=np.linalg.solve(a,offset[good])
    result=v.copy()
    for i in range(0,len(v),3000):
        result[i:i+3000]+=kernel(v[i:i+3000])@basis
    return result


def height_from_shading(signal,dx=.17,dy=.98,lam=.10,screen=.029):
    """Screened inverse of directional derivative dx*dH/du + dy*dH/dv."""
    h,w=signal.shape
    kx=(2*np.pi*fft.rfftfreq(w)).astype('f')[None,:]
    ky=(2*np.pi*fft.fftfreq(h)).astype('f')[:,None]
    dot=dx*kx+dy*ky
    denom=dot*dot+lam*(kx*kx+ky*ky)+screen**2
    return fft.irfft2(fft.rfft2(signal)*(-1j*dot/denom),s=(h,w)).real


def silhouette_pass():
    model=load()
    data=selected()
    obs=[observation(o,model) for o in data]
    initial,_,_=restore(CP/'01_pca')
    fit=contour_fit(model,data,obs,initial)
    save_fit(CP/'02_contour',model,data,obs,fit,model.reconstruct(fit.identity),
             'Refit cranial support lines, ear positions, identity, perspective and expressions. Refer to 01_pca/overlay_0.png.')


def _sample_arc(path,x):
    path=np.asarray(path)
    p=path[np.argsort(path[:,0])]
    return np.interp(x,p[:,0],p[:,1])


def dense_observations(model,view,o,c,v,clay=None):
    """Feature and surface constraints, including the visible rendered lip seam."""
    xy=c.project(v)
    ids_out,offsets,confidences=[],[],[]
    ann=view['ann']
    def add(ids,delta,conf):
        ids=np.atleast_1d(ids)
        delta=np.atleast_2d(delta)
        ids_out.extend(ids)
        offsets.extend(c.unproject(xy[ids]+delta,c.depth(v[ids]))-v[ids])
        confidences.extend(np.broadcast_to(conf,(len(ids),)))
    diff=o.target-xy[o.ids]
    mult=np.clip(o.weights*1.24,0.,1.)
    mult[:17]=0.
    mult[17:27]*=.46
    mult[31:36]*=.60
    mult[36:48,0]*=.68
    mult[60:68,0]*=.42
    mult[68:,:]*=.76
    add(o.ids[17:],(diff*mult)[17:],np.mean(o.weights[17:],axis=1))
    if abs(view['row']['yaw_deg'])<24:
        idx,target,n,delta=support(model,v,c,view,72)
        add(idx,(target-xy[idx])*.94,.65 if 'outline' in ann else .32)
    if 'ear_bounds' in ann:
        # Smoothly return the lower ear behind the cheeks at this viewpoint.
        for k,group in enumerate([np.arange(7433,8158),np.arange(6706,7433)]):
            sign=2*k-1
            x0,y0=ann['ear_bounds'][k]
            ctrl=[]
            for height in [0,40,85,130,180]:
                j=group[np.argmax(sign*xy[group,0]-.003*(xy[group,1]-y0-height)**2)]
                ctrl.append(j)
            goal=x0-sign*np.array([0,6,21,34,44])
            d=np.stack([goal-xy[ctrl,0],np.full(len(ctrl),y0-xy[ctrl[0],1])*.61],1)
            add(ctrl,d,.48)
    if 'eyelids' in ann:
        for k,base in enumerate([1507,3721]):
            opening=np.array(ann['eyelids'][k],float)
            for ids,p in [(np.arange(base+22,base+40),opening[:8]),
                          (np.arange(base+1,base+21),np.vstack([opening[7:],opening[0]]))]:
                y=_sample_arc(p,xy[ids,0])
                disp=(y-xy[ids,1])*.84
                add(ids,np.column_stack([np.zeros(len(ids)),np.clip(disp,-4,4)]),.41)
    if clay is not None and 'lip_seam' in ann:
        # Search for the seam in the actual previous Cycles proof at each
        # anchor rather than interpreting every dark photo pixel as depth.
        for k in (60,61,62,63,64,65,66,67):
            i=o.ids[k];x,y=np.rint(xy[i]).astype(int)
            column=clay[y-10:y+11,x-3:x+4].mean(1)
            y0=np.argmin(column)+y-10
            goal=_sample_arc(ann['lip_seam'],x)
            close= .56 if k in (61,62,63) else -.56 if k>=65 else 0.
            add(i,[0,np.clip(goal-y0,-5,5)+close],.75)
        for i,j in [(4615,5080),(4614,5079)]:
            add([i,j],[[3,2],[-2,1]],.52)
    return np.array(ids_out),np.array(offsets),np.array(confidences)


def estimate_relief(view,model,c,v,clay,path):
    # A red-biased intensity reduces the effect of haemoglobin on relief.
    rgb=view['rgb'].astype('f')
    ms=masks(view)
    size=view['row']['face_width_px']/710
    luma=.56*rgb[:,:,0]+.34*rgb[:,:,1]+.10*rgb[:,:,2]
    trusted=safe_skin(ms,size)
    pts=view['pts']
    y,x=np.ogrid[:c.h,:c.w]
    # Avoid interpreting beard pigment, spectacle cast shadows or nostrils as folds.
    trusted*=1-.90*blur((y>pts[2,1]).astype('f').repeat(c.w,axis=1),20*size)
    trusted*=1-.68*blur(np.roll(ms['frame'],round(25*size),axis=0),12*size)
    a=blur(np.log(luma+26.),5.5*size)
    b=blur(np.log(clay.astype('f')+26.),5.5*size)
    r=a-1.0*b
    r-=blur(r,45*size)
    signal=blur(np.clip(r*1.65,-.30,.30)*trusted,3*size)
    h=height_from_shading(signal,.145,.96,lam=.24,screen=.022/size)
    h=blur(h,3*size)
    np.savez_compressed(path/'shape_from_shading.npz',signal=signal,mask=trusted,height_px=h)
    cv.imwrite(str(path/'relief.png'),np.clip(128+h*13,0,255).astype('uint8'))
    xy=c.project(v)
    tri=model.triangles()
    length=c.depth(v)
    depth,which,_=rasterize(xy,tri,length,c.w,c.h,True)
    good=(abs(sample(depth,xy)-length)<1.3)&(np.arange(len(v))<6706)
    vis=smooth(((normals(v,tri)@c.r[2])-.29)/.36)
    inside=sample(trusted,xy)
    dh=sample(h,xy)*length/c.f
    dh=1.65*np.tanh(dh/1.65)*.85
    dz=dh*good*vis*smooth(inside*1.4)
    # Offset along rays, preserving each landmark's pixel projection.
    return (c.origin-v)*(dz/length)[:,None]


def validate_change(model,before,after):
    t=model.triangles(0,11144)
    def fn(v):
        return np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    a,b=fn(before),fn(after)
    cosine=(a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1.e-10)
    return {'inverted_vs_previous':int((cosine<0).sum()),
            'normal_cosine_p01':np.percentile(cosine,1),
            'max_delta_mm':np.linalg.norm(after-before,axis=1).max()}


def refine():
    model=load()
    data=selected()
    obs=[observation(o,model) for o in data]
    fit,neutral,posed=restore(CP/'02_contour')
    clay=cv.imread(str(CP/'02_contour/clay.png'),cv.IMREAD_GRAYSCALE)
    if clay is None or clay.shape!=data[0]['rgb'].shape[:2]:
        raise RuntimeError('Missing camera matched clay proof')
    path=CP/'03_relief'
    path.mkdir(exist_ok=True)
    rows=[dense_observations(model,view,o,c,v,clay if i==0 else None)
          for i,(view,o,c,v) in enumerate(zip(data,obs,fit.cameras,posed))]
    ids,offset,confidence=[np.concatenate(col) for col in zip(*rows)]
    shape=regularize(neutral,model.faces,ids,offset,confidence)
    sfs=estimate_relief(data[0],model,fit.cameras[0],posed[0],clay,path)
    after=shape+sfs
    stats=validate_change(model,neutral,after)
    if stats['inverted_vs_previous']>0:
        raise ValueError(f'Deformation foldover: {stats}')
    save_fit(path,model,data,obs,fit,after,dict(
        changes='Refine eye, alar and lip arcs, head silhouette, ear projection plus masked, screened directional shape from shading.',
        surface=stats,light_residual_peak_mm=np.max(np.linalg.norm(sfs,axis=1)),
        previous='02_contour/clay.png',mean_abs_update_mm=np.mean(np.linalg.norm(after-neutral,axis=1))))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['contour','relief'])
    if parser.parse_args().task=='contour':
        silhouette_pass()
    else:
        refine()
