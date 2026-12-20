"""Keep personalized post-fit displacements when removing the modeled expression in millimetres."""
import numpy as np


def estimate(live,posed,neutral,delta):
    arrays=[np.asarray(t,'d') for t in (live,posed,neutral,delta)]
    if (any(t.shape!=arrays[0].shape or t.ndim!=2 or t.shape[1]!=3 or not np.isfinite(t).all()
          for t in arrays) or not len(arrays[0])):
        raise ValueError('Unregistered cage shapes')
    live,posed,neutral,delta=arrays
    if np.max(abs(live-posed-delta))>.0002:
        raise ValueError('The expression template no longer matches the published surface')
    return live+(neutral-posed)


def norm(v):
    return np.sqrt(np.sum(v*v,axis=-1))


def recede(p,root,hit,distance,width):
    """Local wet-surface displacement along the measured hair towards its base, in mm."""
    p,root,hit=[np.asarray(x,'d') for x in (p,root,hit)]
    if (p.ndim!=2 or p.shape[1]!=3 or root.shape!=(3,) or hit.shape!=(3,)
            or not np.isfinite(p).all() or not np.isfinite([root,hit]).all()
            or not np.isfinite([width,distance]).all() or width<=0. or distance<=0.
            or norm(root-hit)<1.e-8):
        raise ValueError('Invalid lash contact')
    falloff=np.exp(-.5*(norm(p-hit)/width)**2)
    return falloff[:,None]*distance*(root-hit)/norm(root-hit)


def wet_safe(prior,bounds):
    required={key+side for side in 'RL' for key in ('Tear line.','Tear line.film.','Medial canthus.')}
    return required<=prior.keys() and all(
        mesh['flips']==mesh['intersections']==0 and
        bounds[0]<=mesh['min_area_ratio']<=mesh['max_area_ratio']<=bounds[1]
        for mesh in prior.values())


def dot(a,b):
    return np.sum(a*b,axis=-1)


def normalize(v):
    length=norm(v)
    if not np.isfinite(length).all() or np.any(length<=1.e-10):
        raise ValueError('Degenerate local frame')
    return v/length[:,None]


def frames(tri):
    tangent=normalize(tri[:,1]-tri[:,0])
    normal=normalize(np.cross(tangent,tri[:,2]-tri[:,0]))
    return np.stack((tangent,np.cross(normal,tangent),normal),axis=1)


def transport(p,closest,source,destination):
    """Map the closest attachment barycentrically. Rigidly rotate the strand, including its embedded root."""
    if (p.ndim!=3 or p.shape[-1]!=3 or closest.shape!=(len(p),3)
           or source.shape!=destination.shape or source.shape!=(len(p),3,3)):
        raise ValueError('Unexpected attachment geometry')
    a,b,c=source.transpose(1,0,2).astype('d')
    t=b-a
    u=c-a
    n=np.cross(t,u)
    d=dot(n,n)
    if np.any(d<=1.e-16):
        raise ValueError('Singular barycentric triangle')
    w1=dot(n,np.cross(closest-a,u))/d
    w2=dot(n,np.cross(t,closest-a))/d
    weights=np.stack([1.-w1-w2,w1,w2],axis=-1)
    if not np.isfinite(weights).all() or np.max(abs(weights))>1.015 or np.min(weights)<-.015:
        raise ValueError('Unbounded attachment weights')
    translated=np.einsum('ij,ijk->ik',weights,destination)
    matrix=frames(source).transpose(0,2,1)@frames(destination)
    updated=translated[:,None]+(p-closest[:,None])@matrix
    if not np.isfinite(updated).all():
        raise ValueError('Invalid strand origin')
    return updated


def triangles(q):
    return np.concatenate((q[:,[0,1,2]],q[:,[0,2,3]]))


def distortion(reference,rest,q):
    index=triangles(q)
    def area(v):
        a,b,c=v[index].transpose(1,0,2).astype('d')
        return np.cross(b-a,c-a)
    a=area(reference)
    b=area(rest)
    if norm(a).min()<=1.e-10:
        raise ValueError('Degenerate base cage')
    ratio=norm(b)/norm(a)
    return dict(flips=int(np.count_nonzero(dot(a,b)<=0.)),
           min_area_ratio=float(ratio.min()),max_area_ratio=float(ratio.max()),
           quantiles=np.percentile(ratio,[1,50,99]).tolist())


def tissue(reference,moved,q,bounds,radius):
    """Use the least smoothing needed to prevent folds in the independent tear ribbons.

    Adjacent tears share a surface tangent even if their nearest point on the
    head jumped from one eyelid to the other. Regularize displacement across
    edges of that tissue only. Lengths and smoothing supports are in mm.
    """
    if (not np.isfinite([reference,moved]).all() or radius<=0.
           or not 0.<bounds[0]<1.<bounds[1] or len(reference)>2200):
        raise ValueError('Invalid tissue field')
    before=distortion(reference,moved,q)
    def within(stats):
        return (stats['flips']==0 and stats['min_area_ratio']>=bounds[0]
                and stats['max_area_ratio']<=bounds[1])
    if within(before):
        return moved,dict(before=before,after=before,support_mm=0.,maximum_mm=0.)
    # Unweighted per-triangle gradient energy also protects very narrow cells.
    # Edge length alone cannot detect folding over a long, thin triangle.
    T=triangles(q)
    difference=np.array([[-1.,1.,0.],[-1.,0.,1.]])
    coordinates=difference@reference[T]
    metric=coordinates@coordinates.transpose(0,2,1)
    if np.min(np.linalg.det(metric))<1.e-16:
        raise ValueError('Collapsed wet tissue')
    blocks=difference.T@np.linalg.inv(metric)@difference
    n=len(reference)
    lap=np.zeros((n,n))
    np.add.at(lap,(T[:,:,None],T[:,None,:]),blocks)
    for size in radius*np.array([.25,.5,.8,1.,1.1,1.2,1.4,2.]):
        shift=np.linalg.solve(np.eye(n)+size*size*lap,moved-reference)
        proposed=reference+shift
        after=distortion(reference,proposed,q)
        if within(after) and all(within(distortion(reference,reference+w*shift,q))
                                 for w in (.25,.5,.75)):
            return proposed,dict(before=before,after=after,support_mm=float(size),
                     maximum_mm=float(norm(proposed-moved).max()))
    raise ValueError('Unresolved local tissue folding')
