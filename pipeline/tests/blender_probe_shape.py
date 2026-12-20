from pathlib import Path
import sys,bpy,numpy as np
sys.path.insert(0,str(Path.cwd()))
from scripts import scene,probe_shape
from scripts.build_skin_material import MAIN
s=bpy.context.scene
ob=bpy.data.objects[MAIN]
key=ob.data.shape_keys.key_blocks['Photo expression']
base=probe_shape.initial(key)
d=np.zeros_like(base)
d[::20,2]=.041
d[::21,1]=-.11
probe_shape.set_pose(key,base,d)
scene_pt=probe_shape.initial(key)
assert np.allclose((scene_pt-base)*1000.,d@scene.BASIS.T,atol=.000023)
probe_shape.set_pose(key,base,-d)
scene_pt=probe_shape.initial(key)
assert np.allclose((scene_pt-base)*1000.,-d@scene.BASIS.T,atol=.000023)
probe_shape.set_pose(key,base,np.zeros_like(d))
assert np.array_equal(probe_shape.initial(key),base)
try:
    probe_shape.set_pose(key,base,np.full_like(d,2.4))
    raise AssertionError('Accepted a displacement beyond the calibration range')
except ValueError:
    pass
print('Absolute, paired displacements verified on',len(base),'points')
