"""Bake signed relief and tangent normals by corresponding high-res UV loops.

Matching Catmull-Clark parameterizations allow a deterministic surface-to-
surface transfer, without rays accidentally hitting the opposing eyelid or lip.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def recompute(v,quads):
    normals=np.zeros_like(v)
    for f in range(len(quads)):
        a,b,c,d=quads[f]
        ax=v[c,0]-v[a,0]; ay=v[c,1]-v[a,1]; az=v[c,2]-v[a,2]
        bx=v[d,0]-v[b,0]; by=v[d,1]-v[b,1]; bz=v[d,2]-v[b,2]
        x=ay*bz-az*by
        y=az*bx-ax*bz
        z=ax*by-ay*bx
        for i in (a,b,c,d):
            normals[i,0]+=x; normals[i,1]+=y; normals[i,2]+=z
    for i in range(len(v)):
        scale=1./max(1.e-12,np.sqrt(normals[i,0]**2+normals[i,1]**2+normals[i,2]**2))
        normals[i,0]*=scale; normals[i,1]*=scale; normals[i,2]*=scale
    return normals


@njit(cache=True)
def vertex_height(q,uv,height):
    n=q.max()+1
    out=np.zeros(n,np.float32)
    count=np.zeros(n,np.int32)
    h,w=height.shape
    for f in range(len(q)):
        for k in range(4):
            x=uv[f,k,0]*w-.5
            y=(1-uv[f,k,1])*h-.5
            a=min(w-2,max(0,int(x)))
            b=min(h-2,max(0,int(y)))
            u=x-a; v=y-b
            value=(height[b,a]*(1-u)+height[b,a+1]*u)*(1-v)+(height[b+1,a]*(1-u)+height[b+1,a+1]*u)*v
            i=q[f,k]
            out[i]+=value
            count[i]+=1
    for i in range(n):
        out[i]/=max(count[i],1)
    return out


@njit(cache=True)
def bake(v,n,nn,q,uv,heights,size):
    normal=np.zeros((size,size,3),np.float32)
    disp=np.zeros((size,size),np.float32)
    mask=np.zeros((size,size),np.bool_)
    for f in range(len(q)):
        for b0 in (1,2):
            i0=q[f,0]; i1=q[f,b0]; i2=q[f,b0+1]
            ax=uv[f,0,0]*size-.5; ay=(1-uv[f,0,1])*size-.5
            bx=uv[f,b0,0]*size-.5; by=(1-uv[f,b0,1])*size-.5
            cx=uv[f,b0+1,0]*size-.5; cy=(1-uv[f,b0+1,1])*size-.5
            left=max(0,int(np.ceil(min(ax,bx,cx))))
            right=min(size-1,int(np.floor(max(ax,bx,cx))))
            top=max(0,int(np.ceil(min(ay,by,cy))))
            bottom=min(size-1,int(np.floor(max(ay,by,cy))))
            det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
            if left>right or top>bottom or abs(det)<1.e-10:
                continue
            # dP/dU, with V up, Y down in image arrays
            tx=((v[i1,0]-v[i0,0])*(cy-ay)-(v[i2,0]-v[i0,0])*(by-ay))/det
            ty=((v[i1,1]-v[i0,1])*(cy-ay)-(v[i2,1]-v[i0,1])*(by-ay))/det
            tz=((v[i1,2]-v[i0,2])*(cy-ay)-(v[i2,2]-v[i0,2])*(by-ay))/det
            sign=-1. if det>0 else 1.
            for y in range(top,bottom+1):
                for x in range(left,right+1):
                    u=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/det
                    w=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/det
                    r=1.-u-w
                    if min(u,w,r)<-1.e-6:
                        continue
                    nx=n[i0,0]*u+n[i1,0]*w+n[i2,0]*r
                    ny=n[i0,1]*u+n[i1,1]*w+n[i2,1]*r
                    nz=n[i0,2]*u+n[i1,2]*w+n[i2,2]*r
                    fl=1./max(1.e-10,np.sqrt(nx**2+ny**2+nz**2))
                    nx*=fl; ny*=fl; nz*=fl
                    dx=nn[i0,0]*u+nn[i1,0]*w+nn[i2,0]*r
                    dy=nn[i0,1]*u+nn[i1,1]*w+nn[i2,1]*r
                    dz=nn[i0,2]*u+nn[i1,2]*w+nn[i2,2]*r
                    dot=nx*tx+ny*ty+nz*tz
                    sx,sy,sz=tx-dot*nx,ty-dot*ny,tz-dot*nz
                    scale=1./max(1.e-10,np.sqrt(sx*sx+sy*sy+sz*sz))
                    sx*=scale; sy*=scale; sz*=scale
                    en=1./max(1.e-10,np.sqrt(dx*dx+dy*dy+dz*dz))
                    normal[y,x,0]=en*(sx*dx+sy*dy+sz*dz)
                    normal[y,x,1]=en*sign*((ny*sz-nz*sy)*dx+(nz*sx-nx*sz)*dy+(nx*sy-ny*sx)*dz)
                    normal[y,x,2]=en*(nx*dx+ny*dy+nz*dz)
                    disp[y,x]=heights[i0]*u+heights[i1]*w+heights[i2]*r
                    mask[y,x]=True
    return normal,disp,mask


@njit(cache=True)
def _edge_limit(v,n,q,h):
    """Limit normal offsets on narrow faces before they can cross a fold."""
    caps=np.full(len(v),100.,np.float32)
    for f in range(len(q)):
        for j in range(4):
            a=q[f,j]
            b=q[f,(j+1)&3]
            d=0.
            angle=0.
            for k in range(3):
                d+=(v[a,k]-v[b,k])**2
                angle+=(n[a,k]-n[b,k])**2
            safe=.24*np.sqrt(d/(.24+angle))
            caps[a]=min(caps[a],safe)
            caps[b]=min(caps[b],safe)
    result=h.copy()
    for i in range(len(v)):
        # Fade relief at virtual zero width (opposing vermilion corners).
        result[i]=min(caps[i],max(-caps[i],h[i]))*min(1.,caps[i]/.009)
    return result


@njit(cache=True)
def check_normals(v,d,q,affected=None):
    invalid=0
    for f in range(len(q)):
        for j in (1,2):
            i0,i1,i2=q[f,0],q[f,j],q[f,j+1]
            ux,uy,uz=0.,0.,0.
            for t in range(2):
                p=v if t==0 else d
                ax=p[i1,0]-p[i0,0]; ay=p[i1,1]-p[i0,1]; az=p[i1,2]-p[i0,2]
                bx=p[i2,0]-p[i0,0]; by=p[i2,1]-p[i0,1]; bz=p[i2,2]-p[i0,2]
                x=ay*bz-az*by; y=az*bx-ax*bz; z=ax*by-ay*bx
                if t==0:
                    ux=x; uy=y; uz=z
                elif ux*x+uy*y+uz*z<0:
                    invalid+=1
                    if affected is not None:
                        affected[i0]=affected[i1]=affected[i2]=True
    return invalid


def bounded_detail(v,n,q,h):
    """Reduce only offsets that reverse a triangle or a vertex normal."""
    result=_edge_limit(v,n,q,h)
    before=recompute(v,q)
    # Shortest-edge caps miss skewed triangles and nearly cancelling normals.
    # Try smaller offsets first, then restore local vertices to the fitted
    # surface. Retest neighbours since their faces share the edited vertices.
    for scale in (.125,.125,0.,0.,0.):
        posed=v+n*result[:,None]
        affected=np.zeros(len(v),bool)
        check_normals(v,posed,q,affected)
        inverted=np.sum(before*recompute(posed,q),axis=1)<0
        if inverted.any():
            affected[q[inverted[q].any(axis=1)]]=True
        if not affected.any():
            break
        result[affected]*=scale
    # Both bake paths independently audit the final displaced mesh.
    return result
