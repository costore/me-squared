"""Dark tissue colour under the original warm viewing illumination."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import bpy,numpy as np
from scripts.optical_scene import tint_tissue
from scripts.common import ROOT
for name in ['Sclera.L','Iris.L','Sclera.R','Iris.R']:
    c=[1.11,.97,.84]
    mat=bpy.data.materials[name]
    texture=next(n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE')
    cached=texture.image
    tint_tissue(mat,c)
    b=mat.node_tree.nodes['Principled BSDF']
    mix=b.inputs['Base Color'].links[0].from_node
    assert mix.operation=='MULTIPLY'
    np.testing.assert_allclose(mix.inputs[1].default_value,c,atol=.00001)
    assert mix.inputs[0].is_linked and texture.image==cached and texture.outputs['Color'].is_linked
print('PASS per-surface optical tints')
