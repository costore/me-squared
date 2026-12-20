"""Assess studio catchlights in the projected iris at the macro and calibrated viewpoints."""
import numpy as np
import cv2 as cv
from scipy.spatial.transform import Rotation
from .common import CP,read,write
from .feedback import WORK,load_rgb


def aperture(ring,border,camera):
    w,h=camera['resolution']
    R=np.array(camera['camera_matrix'],float)[:3,:3]
    position=np.array(camera['position_m'],float)
    focal=w*camera['lens_mm']/36.
    def draw(points):
        a=(np.asarray(points)-position)@R
        xy=a[:,:2]*[focal,-focal]/-a[:,2:]+[w*.5-.5,h*.5-.5]
        result=np.zeros((h,w),dtype='u1')
        cv.fillPoly(result,[np.rint(xy).astype('i')],1)
        return result
    k=max(1,round(w/440.))
    return cv.erode(draw(ring)*draw(border),np.ones((k*2+1,k*2+1),'u1'))>0


def details(image,area):
    from .portraits import reflex
    measured=reflex(image,area)
    # Studio criterion. An oversized connected reflection covers the iris
    # while a totally diffuse eye has no identifiable wet glint.
    excess=max(0.,measured['cluster']-.038)
    broad=max(0.,measured['active']-.087)
    flat=max(0.,.006-measured['active'])
    dark=max(0.,.218-measured['peak'])
    unlit=max(0.,.041-measured['median'])
    loss=.562*excess+.12*broad+.791*flat+.054*dark+.141*unlit
    return dict(cost=loss,sites=int(area.sum()),**measured)


def iris_frame(eye,optics):
    z=np.array(eye['axis'])
    x=np.cross([0.,1.,0.],z)
    x/=np.linalg.norm(x)
    frame=np.column_stack([x,np.cross(z,x),z])
    side=eye['side']
    yaw,pitch=optics.get('axis_shift_rad',{}).get(side,[0.,0.])
    active=optics.get('detailed',{}).get('stroma',{}).get('active',{})
    pitch+=np.deg2rad(active.get('pitch_deg',[0.,0.])['RL'.index(side)])
    frame=frame@Rotation.from_euler('YX',[yaw,-pitch]).as_matrix()
    return frame


def area_from_pose(camera):
    folder=WORK/camera['version']
    head=np.load(CP/'04_surface/view0_level1.npz')['v']+np.load(folder/'delta.npy')
    optics=read(folder/'params.json')['optical_scene']
    eye=next(q for q in read(CP/'06_features/fit.json')['eyes'] if q['side']=='R')
    frame=iris_frame(eye,optics)
    t=np.linspace(0.,2*np.pi,139)
    distance=np.sqrt(eye['radius']**2-eye['iris']**2)
    outline=np.c_[np.cos(t)*eye['iris']*.89,np.sin(t)*eye['iris']*.89,np.full(len(t),distance+.02)]
    rim=outline@frame.T+eye['center']
    def world(v):
        return v[:,[0,2,1]]*[.001,-.001,.001]
    return aperture(world(rim),world(head[1507:1547]),camera)


def assess(folder):
    camera=read(folder/'eye.json')
    image=load_rgb(folder/'eye.png')
    mask=area_from_pose(camera)
    result=details(image,mask)
    write(folder/'glint.json',result)
    h,w=mask.shape
    y,x=np.where(mask)
    edge=cv.morphologyEx(mask.astype('u1'),cv.MORPH_GRADIENT,np.ones((3,3),'u1'))
    image[edge>0]=[.071,.716,.71]
    margin=round(.022*w)
    area=image[max(0,y.min()-margin):y.max()+margin,max(0,x.min()-margin):x.max()+margin]
    cv.imwrite(str(folder/'visible_iris.png'),np.uint8(np.clip(area[:,:,::-1],0,1)*255.))
    return result
