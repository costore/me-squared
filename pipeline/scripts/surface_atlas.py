"""Select subregions of the registered sculpt with per-loop UVs and guarded padding."""
import cv2 as cv
import numpy as np
from .common import CP
from .face_model import triangulate,loop_triangles
from .generate_textures import _gutter
from .raster import rasterize


def chart(v,q,uv,support,size):
    include=np.asarray(support)>0
    keep=include[q].any(axis=1)
    subset=q[keep]
    if not len(subset):
        raise ValueError('No target surface on this chart')
    loop=loop_triangles(subset)
    grid=uv[keep].reshape(-1,2)*[size,-size]+[-.5,size-.5]
    left,top=np.maximum(0,np.floor(grid.min(axis=0)).astype(int))
    right,bottom=np.minimum(size,np.ceil(grid.max(axis=0)).astype(int)+1)
    _,index,weights=rasterize(grid-[left,top],loop,np.ones(len(grid)),right-left,bottom-top)
    rows,cols=np.where(index>=0)
    ids=triangulate(subset)[index[rows,cols]]
    xyz=np.einsum('ijk,ij->ik',v[ids],weights[rows,cols])
    return rows+top,cols+left,xyz


def spread(valid,change,radius):
    dst,src=_gutter(valid,radius)
    keep=change.ravel()[src]
    return dst[keep],src[keep]


def process(source,folder,high,region,update,keys=('albedo','roughness','subsurface','specular')):
    """Modify physical channels only on the chosen surface and its UV bleed."""
    valid=np.load(CP/'05_skin/valid.npy')
    with np.load(high/'registered.npz') as data:
        v=np.load(high/'portrait_sculpt.npy')
        y,x,pos=chart(v,data['q'],data['uv'],region(v),len(valid))
    changed=region(pos)>.00001
    y,x,pos=y[changed],x[changed],pos[changed]
    mask=np.zeros_like(valid)
    mask[y,x]=True
    dst,src=spread(valid|mask,mask,24)
    def load(key):
        raw=cv.imread(str(source/(key+'.png')),cv.IMREAD_UNCHANGED)
        if raw is None or raw.shape[:2]!=valid.shape or raw.dtype not in (np.uint8,np.uint16):
            raise ValueError('Wrong size or bit depth on '+key)
        return raw,np.iinfo(raw.dtype).max
    def read_sites(key):
        raw,limit=load(key)
        a=raw[y,x].astype('f')/limit
        return a[:,::-1] if a.ndim==2 else a
    inputs={key:read_sites(key) for key in keys}
    outputs=update(pos,inputs)
    audit=dict(texels=len(y),gutter=len(dst),channels={})
    for key in keys:
        if key not in outputs:
            raise ValueError('Missing output '+key)
        data=outputs[key]
        raw,limit=load(key)
        if inputs[key].shape!=data.shape or not np.isfinite(data).all():
            raise ValueError('Invalid shape or value on '+key)
        patch=np.rint(np.clip(data,0.,1.)*limit).astype(raw.dtype)
        raw[y,x]=patch[:,::-1] if patch.ndim==2 else patch
        pixels=raw.reshape(-1,*raw.shape[2:])
        pixels[dst]=pixels[src]
        delta=data-inputs[key]
        audit['channels'][key]=dict(bits=raw.dtype.itemsize*8,avg_change=delta.mean(axis=0),
                    p95_abs_change=np.percentile(abs(delta),95,axis=0))
        if not cv.imwrite(str(folder/(key+'.png')),raw,[cv.IMWRITE_PNG_COMPRESSION,2]):
            raise IOError('Cannot save '+key)
    return audit
