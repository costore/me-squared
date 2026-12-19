"""Fit individual rooted 3D shafts by competing for observed dark lines.

Each follicle has one trajectory at any time. Removing its optical density
before testing another path prevents neighbouring guides from explaining
the very same stroke. The line transfer is measured by paired Cycles passes.
"""
from numba import njit
import numpy as np
from .regions import blur
from .finesse import GuideFailure


def unit(p):
    return p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1.e-9)


def bank(p,n,k,stretch,turn,bend,seed):
    """Modify tangential length, angle and curvature, preserving root and elevation."""
    if p.ndim!=3 or p.shape[2]!=3 or n.shape!=p[:,0].shape or k<2:
        raise ValueError('Expected a set of rooted 3D shafts')
    n=unit(n)
    axis=p[:,-1]-p[:,0]
    v=unit(np.cross(n,axis))
    u=np.cross(v,n)
    rng=np.random.default_rng(seed)
    d=rng.uniform(-1.,1.,size=(len(p),k,3))
    d[:,0,:]=0.
    # Cover small displacements at sub-pixel scale as well as larger bends.
    d[:,1::3]*=.35
    d[:,2::3]*=.68
    along,angle,curl=d.transpose(2,0,1)
    length=np.sum(axis*u,axis=1)
    t=np.linspace(0.,1.,p.shape[1])
    a=length[:,None]*(np.cos(angle*turn)*(1.+along*stretch)-1.)
    b=length[:,None]*np.sin(angle*turn)
    h=curl*np.minimum(length[:,None]*.13,bend)
    delta=(a[...,None]*t)[...,None]*u[:,None,None]+(
           b[...,None]*t+h[...,None]*np.sin(t*np.pi))[...,None]*v[:,None,None]
    candidates=p[:,None]+delta
    distance=np.linalg.norm(np.diff(candidates,axis=2),axis=-1).sum(2)
    rel=distance/np.maximum(1.e-7,distance[:,:1])
    penalty=.51*along**2+.92*angle**2+.73*curl**2
    # Bound both arc length and local fold-back, retiring unsafe paths.
    step=np.diff(candidates,axis=2)
    preserve=np.sum(unit(step)*unit(step[:,:1]),axis=-1).min(2)
    invalid=(rel<.805)|(rel>1.195)|(preserve<.47)
    penalty[invalid]=1.e5
    candidates[invalid]=np.broadcast_to(p[:,None],candidates.shape)[invalid]
    penalty[:,0]=0.
    return candidates,penalty


def lifted_width(r,scale,cap):
    """Do not force a pre-existing thick shaft to change when limiting a new radius."""
    return r*np.minimum(scale,np.maximum(1.,cap/np.maximum(r.max(1),1.e-8)))[:,None]


@njit(cache=True)
def _contract(columns,rows,values,weight,orders,residual,cost,prior,lo,hi):
    n,k=cost.shape
    index=np.zeros(n,np.int32)
    gauge=np.ones(n)
    denom=np.zeros(k*n)
    for j in range(n*k):
        for i in range(columns[j],columns[j+1]):
            denom[j]+=weight[rows[i]]*values[i]**2
    record=np.empty(len(orders)+1)
    record[0]=np.sum(weight*residual**2)+np.sum(cost[:,0])
    for step in range(len(orders)):
        for f in orders[step]:
            old=f*k+index[f]
            for i in range(columns[old],columns[old+1]):
                residual[rows[i]]+=values[i]*gauge[f]
            best=1.e100
            choice=0
            radius=1.
            for h in range(k):
                j=f*k+h
                cross=prior[f]
                for i in range(columns[j],columns[j+1]):
                    r=rows[i]
                    cross+=weight[r]*residual[r]*values[i]
                norm=denom[j]+prior[f]
                x=max(lo[f],min(hi[f],cross/norm)) if norm>1.e-18 else 1.
                rank=cost[f,h]+x*(x*norm-2.*cross)
                if rank<best:
                    best=rank
                    choice=h
                    radius=x
            index[f]=choice
            gauge[f]=radius
            q=f*k+choice
            for i in range(columns[q],columns[q+1]):
                residual[rows[i]]-=values[i]*radius
        reg=0.
        for f in range(n):
            reg+=cost[f,index[f]]+prior[f]*(gauge[f]-1.)**2
        record[step+1]=np.sum(weight*residual**2)+reg
    return index,gauge,record


def select(matrix,target,weight,cost,prior,lo,hi,iterations,seed):
    """Alternately minimize exact weighted squared error with one bounded radius per path."""
    a=matrix.tocsc(copy=False)
    a.sum_duplicates()
    n,k=cost.shape
    if (a.shape!=(len(target),n*k) or any(v.shape!=(n,) for v in (prior,lo,hi))
            or weight.shape!=target.shape or np.any(weight<0.) or np.any(prior<0.)
            or np.any(lo>1.) or np.any(hi<1.) or np.any(lo<=0.) or iterations<1):
        raise ValueError('Line response, priors and bounds must be consistent')
    rng=np.random.default_rng(seed)
    orders=np.stack([rng.permutation(n) for _ in range(iterations)])
    residual=target.astype(float)-np.asarray(a[:,::k].sum(1)).ravel()
    ids,r,loss=_contract(a.indptr,a.indices,a.data,weight.astype(float),orders,residual,
                         cost.astype(float),prior.astype(float),lo,hi)
    if not np.isfinite(loss).all() or np.max(np.diff(loss))>max(1.e-6,1.e-6*loss[0]):
        raise GuideFailure('Unstable discrete path assignment')
    return ids,r,dict(cost=loss,initial=loss[0],final=loss[-1],modified=int((ids!=0).sum()),
                      diameter_ratio=np.percentile(r,[0,5,50,95,100]))


def response(density,tau,mask,px):
    """Measure the direct term separate from the broader shadow of overlapping fibres."""
    from scipy.optimize import nnls
    features=np.stack([density,blur(density,1.02*px),blur(density,3.46*px)],-1)
    i=(mask>.04)&(features[...,2]>.014)
    if i.sum()<100:
        raise GuideFailure('No projected brow relief')
    X=features[i].astype('d')
    w=mask[i].astype('d')/(.26+X[:,2])
    y=tau[i]
    weight=w
    for _ in range(5):
        root=np.sqrt(weight)
        gain=nnls(X*root[:,None],y*root)[0]
        error=y-X@gain
        weight=w/np.hypot(1.,error/.135)
    if gain[0]<.016:
        raise GuideFailure('Missing direct response in the paired exposure')
    return gain[0],dict(gains=gain,sites=int(i.sum()),fit_relative=np.sqrt(w@(error**2)/(w@(y**2))))


def route(rows):
    """Select using training pixels only. Hold-outs are examined after committing to a path."""
    available=[r for r in rows[1:] if r['safe']]
    if not available:
        raise GuideFailure('No admissible 3D trajectory')
    ref=rows[0]['train']
    def rating(entry):
        row=entry['train']
        return (.48*row['loss']/ref['loss']+.29*row['detail']/ref['detail']
               +.23*row['luma_mae']/ref['luma_mae'])
    return min(available,key=rating)['index']
