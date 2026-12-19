"""Orthogonal illumination changes on overlapping hairs, solved at the sensor.

Only the material on the existing 3D hair is perturbed. No pixels are copied
to a strand. Independent, disjoint projected curves reuse a Walsh column.
"""
import numpy as np
from scipy import sparse
from scipy.linalg import hadamard


def matrix(n):
    if n<4 or n>256 or n&(n-1):
        raise ValueError('Use a power of two between 4 and 256')
    return hadamard(n,dtype=np.float32)


def assignment(footprint,n):
    """Allocate different codes to shafts that compete for sensor area."""
    matrix(n)
    a=footprint.tocsr()
    if not np.all(np.isfinite(a.data)) or np.any(a.data<0):
        raise ValueError('Invalid footprint')
    length=np.sqrt(np.ravel(a.power(2).sum(axis=0)))
    normalized=a.multiply(1./np.maximum(length,1.e-7))
    adjacency=(normalized.T@normalized).tocsr()
    adjacency.setdiag(0.)
    adjacency.eliminate_zeros()
    order=np.argsort(-np.ravel(adjacency.sum(axis=1)),kind='stable')
    colour=np.zeros(a.shape[1],'i')
    population=np.zeros(n)
    for j in order:
        sel=slice(*adjacency.indptr[j:j+2])
        groups=colour[adjacency.indices[sel]]
        weight=adjacency.data[sel]
        costs=np.bincount(groups,weights=weight,minlength=n)+population*1.e-10
        label=1+np.argmin(costs[1:])
        colour[j]=label
        population[label]+=1
    return colour


def modulation(labels,n):
    if labels.ndim!=1 or np.any((labels<=0)|(labels>=n)):
        raise ValueError('Invalid code column')
    return matrix(n)[:,labels]


def range_for(base,confidence,probe):
    if (base.shape!=confidence.shape or not 0.<probe<=1. or
        not all(np.all((x>=0.)&(x<=1.)) for x in (base,confidence))):
        raise ValueError('Invalid filament values')
    return base*(1.-confidence),base+(np.maximum(base,probe)-base)*confidence


def recover(images,footprint,labels,noise=.002):
    """Recover brightness gain per pixel and fibre via a Walsh transform.

    Any unresolved collisions share radiance in proportion to subpixel
    coverage. Off-support columns cannot inject the background or distant
    reflected shapes into the sparse Jacobian.
    """
    if (images.ndim!=2 or images.shape[1]!=footprint.shape[0] or
          len(labels)!=footprint.shape[1] or not np.isfinite(images).all()):
        raise ValueError('Broken exposure stack')
    n=images.shape[0]
    modulation(labels,n)
    A=footprint.tocsr(copy=True).astype('d')
    A.eliminate_zeros()
    A.sort_indices()
    if np.min(A.data,initial=1.)<=0 or not np.isfinite(A.data).all():
        raise ValueError('Invalid projection')
    I=np.repeat(np.arange(A.shape[0]),np.diff(A.indptr))
    C=labels[A.indices]
    index=C*A.shape[0]+I
    _,inv,counts=np.unique(index,return_inverse=True,return_counts=True)
    inv=inv.reshape(-1)
    total=np.bincount(inv,weights=A.data)[inv]
    fraction=A.data/np.maximum(1.e-12,total)
    y=matrix(n).T@np.asarray(images,'f')*(2./n)
    v=y[C,I].astype(float)
    positive=np.maximum(.0,v-noise)*fraction
    report=dict(measured_entries=len(v),alias_fraction=float((counts[inv]>1).mean()) if len(v) else 0.,
                negative=int((v < -noise).sum()),positive=int(np.sum(positive>0.)),
                color_columns=n-1)
    A.data=positive
    A.eliminate_zeros()
    return A,report


def footprint_blur(a,shape,sigma):
    """Three by three optical support, dropping coverage beyond the border."""
    h,w=shape
    assert a.shape[0]==h*w and sigma>0
    entries=a.tocoo()
    yy,xx=np.divmod(entries.row,w)
    k=np.exp(-.5*(np.arange(-1,2)/sigma)**2)
    k/=k.sum()
    J=[]
    I=[]
    P=[]
    for y,v in enumerate(k,-1):
        for x,u in enumerate(k,-1):
            valid=(xx+x>=0)&(xx+x<w)&(yy+y>=0)&(yy+y<h)
            J.append(entries.col[valid])
            I.append(entries.row[valid]+y*w+x)
            P.append(entries.data[valid]*(u*v))
    return sparse.csr_matrix((np.concatenate(P),(np.concatenate(I),np.concatenate(J))),shape=a.shape)
