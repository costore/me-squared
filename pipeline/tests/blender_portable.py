"""Exercise the native pigment graph against the response stored at export."""
from pathlib import Path
import json,sys,bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import portable_optics as m

record=json.loads(Path(sys.argv[sys.argv.index('--')+1]).read_text())
live=m.from_scene(bpy.context.scene)
if set(live)!=set(record['tissue']):
    raise ValueError('Unexpected optical layer list')
for name,entry in live.items():
    expected=record['tissue'][name]
    kind=entry['pigment_source']
    if kind!=expected.get('pigment_source','vertex' if 'canthus' in name else 'texture'):
        raise ValueError('Incorrect colour source '+name)
    for k,v in entry.items():
        if k!='pigment_source':
            np.testing.assert_allclose(v,expected[k],rtol=1.e-6,atol=1.e-7)
    print(name,kind)
# Revert one eye corner to the original constant shader in memory only.
key='Medial canthus.L'
tree=bpy.data.objects[key].data.materials[0].node_tree
pin=tree.nodes['Principled BSDF'].inputs['Base Color']
for link in list(pin.links):
    tree.links.remove(link)
pin.default_value=(.237,.074,.055,1.)
changed=m.from_scene(bpy.context.scene)[key]
assert changed['pigment_source']=='constant'
np.testing.assert_allclose(changed['factor'],[.237,.074,.055])
print('NATIVE_PIGMENT_OK',len(live))
