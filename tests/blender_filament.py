"""Reopen the light-shaft shader, verify its attributes and the absence of emission paths."""
from pathlib import Path
import bpy,numpy as np,sys,tempfile
sys.path.insert(0,str(Path.cwd()))
from scripts.build_hair import fibre
from scripts.filament import color

with tempfile.TemporaryDirectory() as tmp:
    data=bpy.data.hair_curves.new('sample')
    data.add_curves([5,5,5])
    data.materials.append(fibre('brows',1.,{'model':'HUANG'}))
    ob=bpy.data.objects.new('sample',data)
    bpy.context.collection.objects.link(ob)
    style=dict(pigment=[.56,.49,.4],roughness=.36,scatter=.12)
    for values in ([.2],[-.1,.1,.2],[.1,np.nan,0.]):
        try:
            color(ob,np.array(values),style)
        except ValueError:
            continue
        raise AssertionError(values)
    color(ob,np.array([0.,.2,.83]),style)
    test=str(Path(tmp)/'test.blend')
    bpy.ops.wm.save_as_mainfile(filepath=test)
    bpy.ops.wm.open_mainfile(filepath=test)
    data=bpy.data.objects['sample'].data
    attr=data.attributes['Filament pigment']
    assert attr.domain=='CURVE'
    assert np.allclose([i.value for i in attr.data],[0.,.2,.83])
    n=data.materials[0].node_tree.nodes
    assert n['Material Output'].inputs[0].links[0].from_node.type=='MIX_SHADER'
    assert not any(i.type=='EMISSION' for i in n)
    assert n['Principled Hair BSDF'].inputs['Color'].is_linked
print('FILAMENT_OK')
