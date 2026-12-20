"""Exercise close-up fibre optics on persisted native hair in Blender."""
from pathlib import Path
import bpy,sys,tempfile
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from scripts import detailed
from scripts.build_hair import fibre
from scripts.filament import color

with tempfile.TemporaryDirectory() as tmp:
    data=bpy.data.hair_curves.new('beard')
    data.add_curves([5,5,5])
    obj=bpy.data.objects.new('sample',data)
    obj['region']='beard'
    bpy.context.collection.objects.link(obj)
    data.materials.append(fibre('beard',1.,{'model':'HUANG'}))
    color(obj,np.array([0.,.2,.83]),dict(pigment=[.56,.49,.4],roughness=.36,scatter=.12))
    scene=bpy.context.scene
    defaults=scene.cycles_curves.shape
    detailed.install({},None)
    assert scene.cycles_curves.shape==defaults
    for unsupported in [{'shape':'MISSING'},{'shape':'THICK','parts':{'beard':{'roughness':-1.}}},
                        {'parts':{'unknown':{}}},{'parts':{'beard':{'roughness':float('nan')}}}]:
        try:
            detailed.install({'optics':{'shafts':unsupported}},None)
        except ValueError:
            continue
        raise AssertionError(unsupported)
    detailed.install({'optics':{'shafts':{'shape':'THICK','parts':{'beard':{
                        'roughness':.21,'reflection':1.,'offset_deg':3.5,'random':.13,
                        'transmission':.89,'secondary':.69,'aspect':.85}}}}},None)
    file=str(Path(tmp)/'cross.blend')
    bpy.ops.wm.save_as_mainfile(filepath=file)
    bpy.ops.wm.open_mainfile(filepath=file)
    assert bpy.context.scene.cycles_curves.shape=='THICK'
    curves=bpy.data.objects['sample'].data
    assert np.allclose([v.value for v in curves.attributes['Filament pigment'].data],[0.,.2,.83])
    n=curves.materials[0].node_tree.nodes
    assert not any(i.type=='EMISSION' for i in n)
    k=n['Principled Hair BSDF']
    assert k.model=='HUANG'
    for key,expected in [('Reflection',1.),('Secondary Reflection',.69),('Roughness',.21),
                         ('Transmission',.89),('Random Roughness',.13),('Offset',np.deg2rad(3.5)),
                         ('Aspect Ratio',.85)]:
        assert abs(k.inputs[key].default_value-expected)<.00001,key
    assert k.inputs['Color'].is_linked
print('CROSS_SECTION_OK')
