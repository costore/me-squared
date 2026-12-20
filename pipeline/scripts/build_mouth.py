"""Extract the actual ICT dental arches and tongue. Invisible anatomy is generic."""
import numpy as np
from .common import CP,read
from .face_model import load
from . import scene

GROUP='03 • Mouth'


def mouth(v):
    model=load()
    t=np.array(read(CP/'06_features/fit.json')['tongue'])
    gum=np.setdiff1d(np.arange(14034,17006),t)
    teeth=np.arange(17006,21496)
    upper=model.faces[teeth].min(1)<19247
    for name,subset,rgb,roughness,sss in [
            ('Gingiva and palate',gum,(.308,.075,.065),.37,.34),
            ('Tongue',t,(.36,.092,.084),.415,.31),
            ('Upper teeth',teeth[upper],(.60,.513,.399),.29,.13),
            ('Lower teeth',teeth[~upper],(.54,.459,.359),.31,.13)]:
        mat=scene.simple(name,rgb,roughness,.36)
        b=mat.node_tree.nodes.get('Principled BSDF')
        b.inputs['Subsurface Weight'].default_value=sss
        b.inputs['Subsurface Scale'].default_value=.00065
        b.inputs['Coat Weight'].default_value=.21
        b.inputs['Coat Roughness'].default_value=.17
        faces=model.faces[subset]
        ids,inverse=np.unique(faces,return_inverse=True)
        uv=model.uv[subset]%1.
        o=scene.mesh(name,scene.world(v[ids]),inverse.reshape(faces.shape),GROUP,uv,mat)
        scene.subd(o,1,2)
        o['source']='Generic oral anatomy fitted using the scan prior. Not observed in the input.'
