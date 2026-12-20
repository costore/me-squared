"""Pinhole projection from the ICT coordinates, shared by fitting and Blender."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares


class Camera:
    def __init__(self, width, height, params):
        self.w, self.h = int(width), int(height)
        self.p = np.asarray(params, dtype=float)
        self.f = self.p[6]
        self.r = Rotation.from_rotvec(self.p[:3]).as_matrix()
        self.t = self.p[3:6]*[1.,1.,-1.]
        self.center = np.array([width/2, height/2])

    @property
    def origin(self):
        return -self.t @ self.r

    def depth(self,v):
        return -(v @ self.r[2] + self.t[2])

    def project(self,v):
        q = np.asarray(v) @ self.r.T + self.t
        return self.center + q[..., :2]*[self.f,-self.f]/(-q[...,2:])

    def unproject(self,xy,depth):
        depth = np.broadcast_to(depth, np.shape(xy)[:-1])[...,None]
        xy = (xy-self.center)*[1.,-1.]*depth/self.f
        return (np.concatenate((xy,-depth),axis=-1)-self.t)@self.r

    def to_dict(self):
        return dict(width=self.w, height=self.h, params=self.p, rotation=self.r, origin_mm=self.origin,
                    focal_px=self.f, equiv35_diagonal_mm=43.267*self.f/np.hypot(self.w,self.h),
                    vertical_fov_deg=np.rad2deg(2*np.arctan(self.h/(2*self.f))))

    @staticmethod
    def from_dict(data):
        return Camera(data['width'],data['height'],data['params'])


def pose_from_points(v,xy,w,h,focal,weights=None,angles=None,sigma_log_f=.4):
    if angles is None:
        angles = np.zeros(3)
    vcam = v @ Rotation.from_rotvec(angles).as_matrix().T
    scale = np.linalg.norm(xy-xy.mean(0))/np.linalg.norm(vcam[:,:2]-vcam[:,:2].mean(0))
    tx,ty = (xy.mean(0)-[w/2,h/2])*[1,-1]/scale-vcam[:,:2].mean(0)
    start = np.r_[angles,tx,ty,max(180.,focal/scale+vcam[:,2].mean()),focal]
    def res(p):
        e = Camera(w,h,p).project(v)-xy
        return np.r_[(e if weights is None else e*weights).ravel(),
                     np.log(p[6]/focal)*12/sigma_log_f]
    p = least_squares(res,start,x_scale='jac',loss='soft_l1',f_scale=12.,
                      bounds=([-2,-2,-2,-500,-500,155,max(w,h)*.38],
                              [2,2,2,500,500,8000,max(w,h)*6])).x
    return Camera(w,h,p)
