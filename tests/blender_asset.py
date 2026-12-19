"""Reopen a saved deliverable in a clean Blender process, without executing embedded code."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import bpy
import numpy as np
from scripts.common import CP,CONFIG,read
from scripts.build_skin_material import MAIN
from scripts import studio,scene
doc=bpy.data
assert doc.scenes.get('01 • Portrait') and doc.scenes.get('02 • Photo match')
studio_scene=doc.scenes['01 • Portrait']
photo_scene=doc.scenes['02 • Photo match']
assert bpy.context.scene==studio_scene and len(doc.scenes)==2
assert studio_scene.world!=photo_scene.world
assert studio_scene.camera.name=='Portrait • front'
assert photo_scene.camera.name==studio.REFERENCE
for s,excluded,included in [(studio_scene,studio.REF,studio.LIGHTS),(photo_scene,studio.LIGHTS,studio.REF)]:
    children=s.view_layers[0].layer_collection.children
    assert children[excluded].exclude and not children[included].exclude
    assert all(not obj.hide_render for obj in doc.collections[included].objects)
    assert s.render.resolution_y==CONFIG['render']['long_edge'] and s.render.engine=='CYCLES'
    assert not s.use_nodes and not s.camera.data.show_background_images
assert len([obj for obj in doc.objects if obj.type=='CAMERA'])>=10
assert all(i.packed_file for i in doc.images if i.source=='FILE' and i.users>0)
assert not doc.libraries
assert len(doc.texts) and 'ICT' in doc.texts['Credits.txt'].as_string()
assert all(len(doc.objects['Gaze.'+k].children)>=4 for k in ['R','L'])
assert sum(len(x.data.curves) for x in doc.objects if x.type=='CURVES')>20000
is_high=bool(doc.objects.get('Head • sculpt'))
head=doc.objects['Head • sculpt' if is_high else MAIN]
assert head.name in studio_scene.objects and head.name in photo_scene.objects
assert head.data.uv_layers.active.name=='Portrait'
assert head.data.materials[0].node_tree.nodes['Skin'].inputs['Base Color'].is_linked
assert head.data.materials[0].node_tree.nodes['Skin'].inputs['Normal'].is_linked
assert head.data.materials[0].node_tree.nodes['base_color'].image.size[:]==(4096,4096)
tree=head.data.materials[0].node_tree
credits=doc.texts['Credits.txt'].as_string()
if tree.nodes.get('Epidermal film'):
    assert tree.nodes['Epidermal film'].image.colorspace_settings.name=='Non-Color'
    assert tree.nodes['Skin'].inputs['Coat Weight'].is_linked
    assert tree.nodes['Skin'].inputs['Coat Normal'].is_linked
    assert tree.nodes['Tangent relief'].inputs['Strength'].is_linked==(not is_high)
    assert tree.nodes['micro_normal'].image.packed_file
    assert tree.nodes['micro_normal'].image.size[:]==(4096,4096)
    if tree.nodes['micro_normal'].label=='Inferred microrelief':
        assert 'LivePBR' in credits
if doc.texts.get('Ear attribution.txt'):
    assert 'Artec Group' in credits and 'https://creativecommons.org/licenses/by/3.0/' in credits
if 'studio_name' in studio_scene:
    assert studio_scene.view_settings.view_transform=='AgX'
    assert photo_scene.view_settings.view_transform=='Standard'
if is_high:
    high=CP/studio_scene['bake_dir']
    assert doc.objects.get(MAIN) is None and not head.modifiers
    assert len(head.data.polygons)==read(high/'topology.json')['high_quads']
    positions=np.load(high/'portrait_sculpt.npy',mmap_mode='r')
    ids=np.arange(0,len(positions),8059)
    np.testing.assert_allclose(scene.world(positions[ids]),[head.data.vertices[i].co for i in ids],atol=1.e-7)
    assert not head.data.materials[0].node_tree.nodes['Output'].inputs['Displacement'].is_linked
else:
    assert 20000<=len(head.data.polygons)<=100000
    assert head.data.shape_keys.key_blocks['Photo expression'].value==1.
    assert head.data.materials[0].node_tree.nodes['Output'].inputs['Displacement'].is_linked
    assert doc.collections.get('01 • Face') and not head.hide_render
    assert not {'Upper lip','Lower lip','Lids','Nose','Right brow','Left brow'}-set(head.vertex_groups.keys())
print('ASSET_OK',head.name,len(head.data.polygons),len(doc.objects),len(doc.images))
