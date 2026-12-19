from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import bpy
import numpy as np
from scripts.common import OUT
from scripts.build_skin_material import MAIN
bpy.ops.wm.read_factory_settings(use_empty=True)
path=Path(sys.argv[sys.argv.index('--')+1]) if '--' in sys.argv else OUT/'digital_human.glb'
if 'FINISHED' not in bpy.ops.import_scene.gltf(filepath=str(path.resolve())):
    raise RuntimeError('Cannot import exported model')
doc=bpy.data
head=doc.objects[MAIN]
assert len(head.data.uv_layers)==1 and len(head.data.polygons)==112272
assert all(.148<float(x)<.39 for x in head.dimensions)
assert len(doc.images)>=7 and all(im.size[0]>0 for im in doc.images)
assert sum(o.name.startswith('Fibres • ') for o in doc.objects)==5
assert all(len(doc.objects['Gaze.'+k].children)==4 for k in ('R','L'))
assert all(o.data.materials and len(o.data.polygons)>0 for o in doc.objects if o.type=='MESH')
for o in doc.objects:
    if o.type=='MESH':
        assert np.isfinite(o.dimensions).all()
print('GLB_OK',len(doc.objects),len(doc.images),list(head.dimensions))
