"""Verify each saved imported glTF study has only its own head, frame, fibres and lights."""
from pathlib import Path
import bpy
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import digest,read
from scripts.render import MAIN,TITLES,GLASSES,GROOM

request=Path(sys.argv[sys.argv.index('--')+1])
meta=read(request)
scene=bpy.context.scene
assert scene.get('Portable SHA-256')==meta['hashes']['imported'],'Wrong exchange asset'
assert scene.get('Studio SHA-256')==meta['hashes']['native']
assert digest(meta['glb'])==scene['Portable SHA-256']
active={o for o in bpy.data.objects if o.type=='MESH' and not o.get('lighting_only')}
assert not any(o.name.startswith('old • ') or o.type=='CURVES' for o in bpy.data.objects)
assert len(active)==read(request.parent/'comparison.json')['proof']['meshes']
assert all(not o.hide_render and o.data.materials for o in active)
assert MAIN in bpy.data.objects and not bpy.data.objects[MAIN].data.shape_keys
for title in TITLES:
    other=bpy.data.scenes[title]
    assert other.camera and active<=set(other.objects)
    assert other.render.engine=='CYCLES'
assert len(bpy.data.collections[GROOM].objects)==5
assert all(o.name.startswith('Fibres • ') for o in bpy.data.collections[GROOM].objects)
assert len(bpy.data.collections[GLASSES].objects)>2
for o in active:
    if o.get('pigment_count'):
        assert o.get('pigment_count')==o['strands'] and o.data.color_attributes
assert all(x.packed_file for x in bpy.data.images if x.source=='FILE' and x.users>0)
assert bpy.data.texts.get('Credits.txt')
print('EXCHANGE_SNAPSHOT_OK',len(active),scene['Portable SHA-256'],flush=True)
