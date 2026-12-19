"""Run inside Blender. A verified render must agree with the external camera model."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
import importlib.util
assert importlib.util.find_spec('scripts.scene')
from scripts import scene
from scripts.common import read,CP
scene.reset()
s=bpy.context.scene
cam=read(CP/'01_pca/fit.json')['cameras'][0]
obj=scene.camera_from_fit(cam)
s.render.resolution_x=cam['width']
s.render.resolution_y=cam['height']
s.render.resolution_percentage=100
bpy.context.view_layer.update()
v=np.load(CP/'01_pca/geometry.npz')['posed'][0]
for i in (0,4857,3712,9138,7243,966):
    a=world_to_camera_view(s,obj,Vector(scene.world(v[i])))
    p=v[i]@np.array(cam['rotation']).T+np.array(cam['params'][3:6])*[1,1,-1]
    px=np.array([a.x*s.render.resolution_x,(1-a.y)*s.render.resolution_y])
    target=np.array([cam['width']/2,cam['height']/2])+p[:2]*cam['focal_px']*[1,-1]/(-p[2])
    np.testing.assert_allclose(px,target,atol=.003)
head=scene.head_mesh(v)
assert len(head.data.polygons)==14034
assert len(head.data.vertices)==14062
assert min(l.uv.x for l in head.data.uv_layers.active.data)>=0
assert max(l.uv.x for l in head.data.uv_layers.active.data)<=1
assert len(head.data.uv_layers.active.data) == len(head.data.loops)
print('PASS Blender pinhole, mm transform, skin and cavity topology, UVs')
