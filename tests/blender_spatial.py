from pathlib import Path
import sys,bpy,numpy as np
sys.path.insert(0,str(Path.cwd()))
from scripts.build_skin_material import MAIN
from scripts.probe_spatial import controls,apply

m=bpy.data.objects[MAIN].data.materials[0]
handles=controls(m)
assert len(handles)==6
a=np.array([.9,1.1,1.2,.95,.94,.75,.88,1.48])
apply(handles,a)
assert np.allclose(handles[0].default_value[:3],a[:3])
assert np.allclose([v.default_value for v in handles[1:]],a[3:])
assert m.node_tree.nodes['Skin'].inputs['Base Color'].links[0].from_node.name=='Intensity trial'
assert m.node_tree.nodes['Tangent relief'].inputs['Strength'].links[0].from_node.inputs[0].is_linked
apply(handles,np.ones_like(a))
assert np.allclose([v.default_value for v in handles[1:]],1.)
print('SPATIAL_OK')
