"""Trace dark rim ridges in the source, then fit temples on the current skull."""
import numpy as np
import cv2 as cv
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from .regions import curve,smooth
from .features import frame_fit,lens_surface
from .face_model import triangulate
from .raster import sample,rasterize
from .common import CP,write
from .generate_textures import load_level
from .reconstruct_face import restore


def refine_outline(gray,path,scale,samples=160):
    """Bounded subpixel ridge search on normals, with periodic smoothing."""
    guess=curve(path,samples)
    tan=np.roll(guess,-1,axis=0)-np.roll(guess,1,axis=0)
    tan/=np.maximum(1.e-6,np.linalg.norm(tan,axis=1,keepdims=True))
    normal=tan[:,[1,0]]*[1,-1]
    offsets=np.linspace(-12,12,97)*scale
    field=sample(gray,guess[:,None]+normal[:,None]*offsets[None,:,None])
    dark=gaussian_filter1d(field,2.95,axis=1)
    response=.62*(np.roll(dark,21,axis=1)+np.roll(dark,-21,axis=1))-1.24*dark
    dist=offsets/scale
    cost=response-1.17*dist[None,:]**2-.31*dark
    best=np.argmax(cost[:,20:-20],axis=1)+20
    confidence=np.clip((response[np.arange(samples),best]-9.)/36.,.07,1.)
    def regular(values,sd):
        return gaussian_filter1d(values*confidence,sd,mode='wrap')/gaussian_filter1d(confidence,sd,mode='wrap')
    shift=regular(offsets[best],2.85)
    fitted=guess+shift[:,None]*normal
    profile=sample(gray,fitted[:,None]+normal[:,None]*offsets[None,:,None])
    background=.5*(profile[:,18:26].mean(1)+profile[:,-26:-18].mean(1))
    threshold=.41*background+.59*profile[:,44:53].min(1)
    dark=(profile<=threshold[:,None])&(abs(dist)[None,:]<4.25)
    width=regular(np.clip(.25*dark.sum(1),2.6,6.7),5)*scale
    return fitted,width


def temple(eye,side,v,tri):
    """The hook sits along the retroauricular skin. Follow lateral head sections."""
    sign=2*side-1
    scale=9
    offset=np.array([-42.,-20.])
    screen=(v[:,[2,1]]-offset)*scale
    left,ids,_=rasterize(screen,tri,-sign*v[:,0],scale*180,scale*96)
    x=np.where(ids>=0,-left,0.)
    guides=np.array([[eye[1],eye[2]],[eye[1]+.2,eye[2]-7.],[36.7,70.],
                      [37.5,56.],[38.0,41.],[39.3,19.],[40.35,9.],
                      [40.58,3.],[40.2,-3.],[37.6,-8.0],[28.,-13.0],[16.,-18.8],
                      [9.6,-22.4],[7.1,-23.6]])
    yz=curve(guides,148,False)
    edge=sample(x,(yz[:,::-1]-offset)*scale)
    t=np.linspace(0.,1.,len(yz))
    # Envelope constrained at the measured hinge. End the path beside
    # the neck. Fixed lateral distance from a sphere would leave a floating tip.
    floor=(abs(eye[0])+.16*yz[:,1]*smooth((109-yz[:,1])/99))*(1.-smooth((t-.24)/.32))
    envelope=np.maximum(edge+1.47,floor)
    envelope[:9]=abs(eye[0])
    for width in (6.,4.,2.6,1.5):
        envelope=np.maximum(gaussian_filter1d(envelope,width,mode='nearest'),edge+1.36)
    envelope[:11]=abs(eye[0])+smooth(t[:11]/t[10])*(envelope[10]-abs(eye[0]))
    arm=np.c_[envelope*sign,yz]
    clearance=envelope-edge
    return arm,dict(min_clearance_mm=clearance.min(),tip_clearance_mm=clearance[-1],
                    max_step_mm=np.linalg.norm(np.diff(arm,axis=0),axis=1).max())


def corrected_frames(view,cam,v,q):
    ann=view['ann']
    if 'frames' not in ann:
        return None,{}
    data=frame_fit(ann,cam)
    tri=triangulate(q[:11144*4])
    gray=cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY).astype('f')
    scale=view['row']['face_width_px']/710.
    scores=dict(arms=[],rims=[],pads=[])
    data['radii']=[]
    z,_,_=rasterize(cam.project(v),tri,cam.depth(v),cam.w,cam.h,True)
    for k,sketch in enumerate(ann['frames']):
        sign=2*k-1
        prev=cam.project(data['rims'][k])
        px,diameter=refine_outline(gray,sketch,scale,160)
        rim=lens_surface(px,cam)
        data['rims'][k]=rim
        data['radii'].append(np.clip(.50*diameter*cam.depth(rim)/cam.f,.218,.46))
        scores['rims'].append(dict(mean_adjust_px=np.linalg.norm(px-prev,axis=1).mean(),
                                   median_diameter_px=np.median(diameter)))
        center=px.mean(0)
        strength=np.linspace(.012,.991,26)
        data['shells'][k]=[[lens_surface(center[None,:]+s*(px-center[None,:]),cam,
                        dz+(1-s*s)*bulge) for s in strength] for dz,bulge in [(.31,1.66),(-.85,1.41)]]
        arm,summary=temple(data['hinges'][k][-1],k,v,tri)
        scores['arms'].append(summary)
        data['temples'][k]=arm
        # Refit the silicone rest to the registered nasal wall. The glint
        # in the reference marks the screw centre, not the contact patch.
        raw=np.asarray(ann['pads'][k],float)
        anchor=raw[-2]*.57+raw[-1]*.43
        contact=cam.unproject(anchor,sample(z,anchor))
        screw=contact+[sign*1.52,0.,1.4]
        root=cam.unproject(raw[0],cam.depth(data['supports'][k][0]))
        join=rim[np.argmin(np.linalg.norm(rim-root,axis=1))]
        bar=lens_surface(raw[:2],cam,-.5)
        pts=[join,bar[1]+[0.,0.,-.7],bar[1]+[0.,-.47,-2.2],
             screw+[-sign*.35,2.8,2.1],screw+[-sign*.56,.6,.62],screw]
        data['supports'][k]=curve(pts,52,False)
        scores['pads'].append(dict(anchor=anchor,surface_mm=contact,screw_mm=screw))
    for part,j in [(0,0),(1,-1)]:
        pt=data['bridge'][j]
        rim=data['rims'][part]
        near=rim[np.argmin(np.linalg.norm(rim-pt,axis=1))]
        t=np.linspace(0.,1.,len(data['bridge']))
        data['bridge']+=((1.-t if part==0 else t)**4)[:,None]*(near-pt)[None,:]
    return data,scores


def proposal(parent,folder,cfg,view):
    """Refine the measured frame centre line, curvature, hinge, ear hooks and nose-pad seating."""
    v,n,q,_=load_level(0,1)
    v+=np.load(folder/'delta.npy')
    cam=restore(CP/'03_relief')[0].cameras[0]
    data,scores=corrected_frames(view,cam,v,q)
    if data:
        np.savez(folder/'optics.npz',**data)
        cfg['glasses'].update(precision=True,rim=1.,rim_roughness=.174,reflectance=.047)
    write(folder/'optics.json',scores)
    return scores


def criterion(parent,folder,before,after):
    a=before['regions']['glasses']
    b=after['regions']['glasses']
    if not a or not b:
        return False,dict(reason='No measured frames')
    return b['mae_rgb']<a['mae_rgb'],dict(old_rgb_mae=a['mae_rgb'],new_rgb_mae=b['mae_rgb'])
