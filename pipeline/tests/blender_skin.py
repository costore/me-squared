from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import importlib.util
import bpy
from scripts import scene
scene.reset()
assert importlib.util.find_spec('scripts.build_skin_material')
from scripts.build_skin_material import skin, make_head
m=skin()
n=m.node_tree.nodes
bsdf=n.get('Skin')
assert all(bsdf.inputs[k].is_linked for k in ('Normal','Specular IOR Level','Roughness','Subsurface Weight','Base Color'))
assert n['Output'].inputs['Displacement'].is_linked
assert len({k.image for k in n if k.type=='TEX_IMAGE'})>=7
assert n['base_color'].image.colorspace_settings.name=='sRGB'
assert all(n[k].image.colorspace_settings.name=='Non-Color' for k in ('normal','displacement','roughness'))
head=make_head(m)
assert len(head.data.polygons)==56136
assert head.data.uv_layers.active.name=='Portrait'
assert head.data.shape_keys.key_blocks[1].value==1.
assert head.data.materials[0]==m
assert min(v.co.z for v in head.data.vertices)<-.12
print('PASS linked PBR maps, reference pose and neutral shape')
