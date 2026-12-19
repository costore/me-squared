import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import importlib.util
from scripts import scene
from scripts.common import CP,read
import bpy
import numpy as np
scene.reset()
assert importlib.util.find_spec('scripts.build_eyes')
from scripts.build_eyes import eyes
assert importlib.util.find_spec('scripts.build_mouth')
from scripts.build_mouth import mouth
assert importlib.util.find_spec('scripts.build_glasses')
from scripts.build_glasses import glasses
v=np.load(CP/'03_relief/geometry.npz')['posed'][0]
a,b=eyes(v)
assert a is not b
for pivot in (a,b):
    assert len(pivot.children)>=4
    assert all(obj.type=='MESH' for obj in pivot.children)
    assert all(len(obj.data.polygons)>100 for obj in pivot.children)
    assert any('Cornea' in obj.name for obj in pivot.children)
    assert max(obj.dimensions.x for obj in pivot.children)<.04
mouth(v)
assert len(bpy.data.objects['Tongue'].data.polygons)>300
assert len(bpy.data.objects['Upper teeth'].data.polygons)>1700
assert len(bpy.data.objects['Lower teeth'].data.polygons)>1700
col=glasses()
if read(CP/'06_features/fit.json').get('glasses'):
    assert len(col.objects)>10
    assert all(obj.type=='MESH' for obj in col.objects)
print('PASS ocular layers, dental anatomy and removable frame')
from scripts import build_eyes
from scripts.build_skin_material import make_head,skin
folder=CP/'feedback/p07_anatomy'
poses=np.load(CP/'04_surface/view0_level1.npz')['v']+np.load(folder/'delta.npy')
for side in (0,1):
    duct=build_eyes.caruncle(poses,side)
    assert len(duct.data.polygons)>64
    assert .0015<np.ptp([p.co.x for p in duct.data.vertices])<.0055
    assert all(p.area>1.e-14 for p in duct.data.polygons)
print('PASS inner canthus tissue anchored to individual eyelids')
