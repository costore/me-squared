"""Mesh health, physical split boundaries and corresponding UV colours."""
import numpy as np
from .raster import sample


def topology(v,q):
    count=len(v)
    edges=np.column_stack([q.ravel(),np.roll(q,-1,axis=1).ravel()]).astype(np.int64)
    key=np.minimum(edges[:,0],edges[:,1])*count+np.maximum(edges[:,0],edges[:,1])
    order=np.argsort(key)
    keys=key[order]
    start=np.r_[0,1+np.flatnonzero(np.diff(keys))]
    valence=np.diff(np.r_[start,len(keys)])
    shared=start[valence==2]
    incoherent=edges[order[shared],0]==edges[order[shared+1],0]
    lengths=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1).reshape(-1,4)
    minimum=lengths.min(1)
    aspect=lengths.max(1)/np.maximum(minimum,1.e-10)
    a,b,c,d=(v[q[:,k]] for k in range(4))
    area=np.linalg.norm(np.cross(c-a,d-b),axis=1)*.5
    return dict(vertices=count,faces=len(q),quad_fraction=1.,edges=len(valence),
       loose_vertices=count-len(np.unique(q)),boundary_edges=int((valence==1).sum()),
       nonmanifold_edges=int((valence>2).sum()),flipped_neighbors=int(incoherent.sum()),
       zero_area_faces=int((area<1.e-9).sum()),zero_length_edges=int((minimum<1.e-6).sum()),
       aspect_p50_p95_p99_worst=np.percentile(aspect,[50,95,99,100]),
       total_area_cm2=area.sum()/100.,finite=bool(np.isfinite(v).all()))


def seam_statistics(q,uv,field):
    order=np.argsort(q.ravel())
    ids=q.ravel()[order]
    arr=uv.reshape(-1,2)[order]
    adjacent=(np.diff(ids)==0)&(np.linalg.norm(np.diff(arr,axis=0),axis=1)>.00005)
    start=np.flatnonzero(adjacent)
    pairs=np.stack([arr[start],arr[start+1]],1)
    pairs.sort(axis=1)
    # Count unique pairs per physical vertex. UV coordinates are not
    # evaluated as distinct if they differ by just a rounding unit.
    key=np.column_stack([ids[start],np.round(pairs.reshape(len(start),4),5)])
    ix=np.unique(key,axis=0,return_index=True)[1]
    starts=start[ix]
    if not len(starts):
        return dict(seam_vertex_pairs=0,mean_abs_rgb_255=None)
    w,h=field.shape[1::-1]
    pos=np.stack([arr[starts],arr[starts+1]],1)*[w,-h]+[-.5,h-.5]
    values=sample(field,pos)
    error=np.abs(values[:,0]-values[:,1])*255
    return dict(seam_vertex_pairs=len(starts),mean_abs_rgb_255=error.mean(),
                p95_abs_rgb_255=np.percentile(error,95),max_abs_rgb_255=error.max())


def paired_uv_edges(q,uv,shape):
    """Gather all chart boundaries which are shared in the connected mesh."""
    a,b=q.ravel(),np.roll(q,-1,axis=1).ravel()
    coords=np.stack([uv.reshape(-1,2),np.roll(uv,-1,axis=1).reshape(-1,2)],axis=1)
    coords[a>b]=coords[a>b,::-1,:]
    codes=np.minimum(a,b).astype('int64')*(int(q.max())+1)+np.maximum(a,b)
    ids=np.argsort(codes)
    start=np.flatnonzero(np.diff(codes[ids])==0)
    pair=np.stack([coords[ids[start]],coords[ids[start+1]]],axis=1)
    pair=pair[(abs(pair[:,0]-pair[:,1]).max(axis=(1,2)))>.00005]
    h,w=shape
    return pair*[w,-h]+[-.5,h-.5]


def match_seams(q,uv,image,radius):
    """Couple corresponding edge samples, extending the correction into the gutter."""
    import cv2 as cv
    from scipy.spatial import cKDTree
    pairs=paired_uv_edges(q,uv,image.shape[:2])
    if not len(pairs):
        return image.copy()
    pixels=np.max(np.linalg.norm(pairs[:,:,0]-pairs[:,:,1],axis=-1),axis=1)
    steps=np.maximum(2,np.ceil(pixels*2.).astype(int))
    ids=np.repeat(np.arange(len(steps)),steps)
    t=((np.arange(len(ids))-(steps.cumsum()-steps)[ids]+.5)/steps[ids])[:,None,None]
    points=pairs[ids,:,0,:]*(1.-t)+pairs[ids,:,1,:]*t
    near=points.reshape(-1,2)
    h,w=image.shape[:2]
    mask=np.zeros((h,w),np.uint8)
    mask[np.clip(np.round(near[:,1]).astype(int),0,h-1),
         np.clip(np.round(near[:,0]).astype(int),0,w-1)]=1
    size=2*int(radius+1)+1
    y,x=np.nonzero(cv.dilate(mask,np.ones((size,size),np.uint8)))
    d,k=cKDTree(near).query(np.stack([x,y],1),k=5,workers=4)
    falloff=np.clip((radius-d[:,0])/max(.1,radius-1.6),0.,1.)
    wgt=1./(.49+d*d)
    wgt=(wgt/wgt.sum(axis=1,keepdims=True)).astype('f')
    gain=(falloff**2*(3.-2.*falloff)).astype('f')
    out=image.copy()
    values=out.reshape((*out.shape[:2],-1))
    for _ in range(3):
        data=sample(values,points)
        delta=(data[:,::-1]-data)*.5
        correction=delta.reshape(-1,values.shape[2])[k]
        values[y,x]+=gain[:,None]*(correction*wgt[:,:,None]).sum(axis=1)
    return np.clip(out,0.,1.)
