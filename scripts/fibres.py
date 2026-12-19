"""A polygonal strand approximation for viewers without Blender Curves."""
import numpy as np


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-12)


def tubes(pos,radii,sides=3):
    """Transport a local frame along each sampled strand and emit outward quads."""
    pos=np.asarray(pos,'f')
    radii=np.asarray(radii,'f')
    count,length,_=pos.shape
    if sides<3 or length<2 or radii.shape!=pos.shape[:2]:
        raise ValueError('Invalid strand dimensions')
    direction=unit(np.gradient(pos,axis=1))
    initial=np.eye(3,dtype='f')[np.argmin(abs(direction[:,0]),axis=-1)]
    u=np.empty_like(direction)
    u[:,0]=unit(np.cross(initial,direction[:,0]))
    for k in range(1,length):
        tangent=direction[:,k]
        u[:,k]=unit(u[:,k-1]-tangent*(u[:,k-1]*tangent).sum(1,keepdims=True))
    v=np.cross(direction,u)
    a=np.arange(sides,dtype='f')*(2.*np.pi/sides)
    ring=u[:,:,None,:]*np.cos(a)[None,None,:,None]+v[:,:,None,:]*np.sin(a)[None,None,:,None]
    mesh=pos[:,:,None,:]+radii[:,:,None,None]*ring
    start=np.arange(count*length*sides,dtype=np.int32).reshape(count,length,sides)[:,:-1]
    b=np.roll(start,-1,axis=2)
    q=np.stack([start,b,b+sides,start+sides],-1)
    return mesh.reshape(-1,3),q.reshape(-1,4)
