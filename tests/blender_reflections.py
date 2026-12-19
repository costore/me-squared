import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import bpy
from scripts import scene
from scripts.common import ROOT,read
scene.reset()
from scripts.optical_scene import reflection_cards
cfg=read(ROOT/'configs/restoration.json')['optics']
cards=reflection_cards(cfg['cards'])
assert len(cards)>=2
for obj in cards:
    assert obj.get('lighting_only')
    assert not obj.visible_camera and not obj.visible_diffuse and not obj.visible_transmission
    assert obj.visible_glossy and not obj.visible_shadow
    assert obj.type=='MESH' and len(obj.data.polygons)>=2
    assert all(p.area>1.e-9 for p in obj.data.polygons)
    assert not obj.data.materials[0].node_tree.nodes.get('Principled BSDF')
    assert obj.data.materials[0].cycles.emission_sampling=='NONE'
print('PASS secondary reflection only, no albedo or image plate contribution')
from scripts.optical_scene import transmission_guard
for obj in cards:
    transmission_guard(obj)
    n=obj.data.materials[0].node_tree.nodes
    assert obj.visible_transmission and not obj.visible_camera and not obj.visible_shadow
    assert n.get('Through both lenses') and n['Through both lenses'].inputs[0].is_linked
    assert n['Path'].outputs['Ray Depth'].is_linked and n['Path'].outputs['Is Transmission Ray'].is_linked
print('PASS limited transmission path depth')
