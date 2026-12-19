"""Signed distance for interacting folds using the normal of the winning triangle.

The earlier guide fits used the nearest *vertex* normal as a proxy. At
a medial axis that vertex can be on the opposite sheet. For publication
we compute each sign from the same triangle as the closest position,
and audit endpoints again on the final displaced and posed head.
"""
import numpy as np
from numba import njit
from .anchor import Contact,_closest


@njit(cache=True)
def barycentric_normal(p,a,b,c,na,nb,nc):
    x=b-a
    y=c-a
    z=p-a
    g=np.dot(x,x)
    h=np.dot(x,y)
    k=np.dot(y,y)
    s=np.dot(x,z)
    t=np.dot(y,z)
    det=g*k-h*h
    if det<1.e-17:
        return na
    u=np.float32((k*s-h*t)/det)
    v=np.float32((g*t-h*s)/det)
    n=na+u*(nb-na)+v*(nc-na)
    mag=np.sqrt(np.dot(n,n))
    if mag<1.e-6:
        return na
    return n/mag


@njit(cache=True)
def signed(points,near,V,Q,offsets,adj,N):
    gaps=np.empty(len(points),np.float32)
    normals=np.empty_like(points)
    for i in range(len(points)):
        p=points[i]
        best=1.e30
        a=b=c=-1
        winner=p
        for j in near[i]:
            for m in range(offsets[j],offsets[j+1]):
                face=Q[adj[m]]
                for t in range(2):
                    k,l,h=face[0],face[1+t],face[2+t]
                    u=_closest(p,V[k],V[l],V[h])
                    dx,dy,dz=p[0]-u[0],p[1]-u[1],p[2]-u[2]
                    r=dx*dx+dy*dy+dz*dz
                    if r<best:
                        winner=u
                        best=r
                        a,b,c=k,l,h
        if a<0:
            raise ValueError('No adjacent triangles')
        n=barycentric_normal(winner,V[a],V[b],V[c],N[a],N[b],N[c])
        normals[i]=n
        gaps[i]=np.sqrt(best)*(1. if np.dot(p-winner,n)>=.0 else -1.)
    return gaps,normals


class Surface(Contact):
    def distance(self,sites,k=4):
        if sites.shape[-1]!=3 or not np.isfinite(sites).all() or k<2:
            raise ValueError('Expected finite XYZ positions and at least two adjacent fans')
        src=np.ascontiguousarray(sites,dtype='f').reshape(-1,3)
        _,near=self.tree.query(src,k=min(k,len(self.v)),workers=6)
        gap,n=signed(src,near,self.v,self.q,*self.fan,self.n)
        return gap.reshape(sites.shape[:-1]),n.reshape(sites.shape)
