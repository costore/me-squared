from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import bpy
import numpy as np
from scripts.common import OUT
from scripts.build_skin_material import MAIN
from mathutils.kdtree import KDTree


def evaluated_points(obj,graph):
    ev=obj.evaluated_get(graph)
    return [(ev.matrix_world@v.co).copy() for v in ev.data.vertices]


def peak_gap_mm(a,b):
    # Allow the importer to reorder or split vertices on shading seams.
    tree=KDTree(len(b))
    for j,p in enumerate(b):
        tree.insert(p,j)
    tree.balance()
    return max(tree.find(p)[2] for p in a)*1000.


path=Path(sys.argv[sys.argv.index('--')+1]) if '--' in sys.argv else OUT/'digital_human.glb'
source=path.with_suffix('.blend')
bpy.ops.wm.open_mainfile(filepath=str(source.resolve()),load_ui=False,use_scripts=False)
bpy.context.view_layer.update()
graph=bpy.context.evaluated_depsgraph_get()
names=[kind+side for side in 'RL' for kind in ('Medial canthus.','Tear line.','Tear line.film.')]
assert bpy.data.objects[MAIN].data.shape_keys.key_blocks['Photo expression'].value==1.
tissue={k:evaluated_points(bpy.data.objects[k],graph) for k in names}
bpy.ops.wm.read_factory_settings(use_empty=True)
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
bpy.context.view_layer.update()
graph=bpy.context.evaluated_depsgraph_get()
errors=[]
for name,expected in tissue.items():
    actual=evaluated_points(doc.objects[name],graph)
    errors.append(max(peak_gap_mm(expected,actual),peak_gap_mm(actual,expected)))
    print('GLB wet surface',name,len(expected),len(actual),errors[-1],flush=True)
# Blender import may introduce float rounding. A switch to the rest pose is much larger.
assert max(errors)<.00025,'Eye attachment moved during interchange'
print('GLB_OK',len(doc.objects),len(doc.images),list(head.dimensions),'wet_mm',max(errors))
