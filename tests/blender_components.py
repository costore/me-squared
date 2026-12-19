"""Check that transient material and accessory ablations restore an editable portrait."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import bpy
from scripts.probe_skin import isolate
from scripts.build_skin_material import MAIN
g=bpy.data.collections['05 • Spectacles']
m=bpy.data.objects[MAIN].data.materials[0]
s=m.node_tree.nodes['Skin'].inputs
def relations():
    return sorted((link.from_node.name,link.from_socket.name,link.to_node.name,link.to_socket.name)
                   for link in m.node_tree.links)
snapshot=relations()
with isolate(m,'gray'):
    assert not s['Base Color'].is_linked and not s['Normal'].is_linked
    assert not m.node_tree.nodes['Output'].inputs['Displacement'].is_linked
    assert g.hide_render
with isolate(m,'diffuse'):
    assert not s['Specular IOR Level'].is_linked and s['Specular IOR Level'].default_value==0
    assert s['Base Color'].is_linked
    assert g.hide_render
with isolate(m,'bare'):
    assert g.hide_render and snapshot==relations()
assert snapshot==relations() and not g.hide_render
print('PASS isolate components without modifying the saved material')
for label,attribute in [('no_gloss','visible_glossy'),('no_shadow','visible_shadow')]:
    values=[getattr(o,attribute) for o in g.objects]
    with isolate(m,label):
        assert not g.hide_render and all(not getattr(o,attribute) for o in g.objects)
    assert values==[getattr(o,attribute) for o in g.objects]
with isolate(m,'no_lens'):
    assert all(o.hide_render==o.name.startswith('Lens') for o in g.objects)
assert snapshot==relations() and not g.hide_render
print('PASS secondary-only visibility changes restore')
