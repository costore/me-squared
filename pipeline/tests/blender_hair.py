import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import importlib.util
import numpy as np
from scripts import scene
scene.reset()
assert importlib.util.find_spec('scripts.build_hair')
from scripts.build_hair import hair
groups=hair()
assert len(groups)>=5
for obj in groups:
    assert obj.type=='CURVES'
    c=obj.data
    assert len(c.position_data)==len(c.points)
    assert len(c.curves)>40
    assert c.attributes['radius'].data[0].value>1.e-6
    assert c.attributes['radius'].data[0].value<.0001
print('PASS hair data and physical radii', [(o.name,len(o.data.curves)) for o in groups])
from scripts.build_hair import fibre
mat=fibre('scalp',.4,dict(model='HUANG',specular={'scalp':.22}))
shader=next(n for n in mat.node_tree.nodes if n.type=='BSDF_HAIR_PRINCIPLED')
assert shader.model=='HUANG' and abs(shader.inputs['Reflection'].default_value-.22)<1.e-6
print("PASS elliptic hair reflection")
