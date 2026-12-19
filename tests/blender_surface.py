from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from scripts import scene
from scripts.common import CP
import importlib.util
assert importlib.util.find_spec('scripts.surfaces')
from scripts.surfaces import evaluate
v=np.load(CP/'03_relief/geometry.npz')['posed'][0]
scene.reset()
head=scene.head_mesh(v)
points,normals,quads,uv=evaluate(head,1)
assert len(quads)==56136
assert np.allclose(np.linalg.norm(normals,axis=1),1,atol=1e-5)
assert uv.shape == (56136,4,2) and uv.max()<1 and uv.min()>0
assert 115 < points[:,2].max() < 145
assert normals[points[:,2].argmax(),2]>.9
assert len(head.modifiers)==0
print('PASS evaluated Catmull-Clark quads and normal conversion')
