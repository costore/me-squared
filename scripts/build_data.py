"""Physical position and surface chart masks on the final registered atlas."""
import numpy as np
from .generate_textures import load_level,atlas_lookup
from .face_model import triangulate
from .bake import recompute
from .raster import interpolate


def maps_for_surface(folder):
    v,_,q,uv=load_level(0,1)
    v+=np.load(folder/'delta.npy')
    n=recompute(v,q)
    tri=triangulate(q)
    which,bary=atlas_lookup(q,uv)
    valid=which>=0
    pos=interpolate(v,tri,which,bary)
    external_faces=11144*4
    outer=(which[valid]%len(q))<external_faces
    ids=np.unique(q[:external_faces])
    return pos,valid,outer,v[ids],n[ids]
