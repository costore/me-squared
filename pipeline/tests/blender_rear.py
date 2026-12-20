"""Validate the measured position and energy in a fresh process, including the two scenes."""
from pathlib import Path
import sys
import numpy as np
import bpy
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_rear_fill import NAME,LOWER,TARGET,PHOTO,studio
from scripts.common import digest,read


def verify(record):
    doc=read(record)
    light=doc['chosen']
    assert bpy.context.scene.name==TARGET and bpy.context.scene['version']==doc['profile']
    for name,spec in [(NAME,light),(LOWER,(light or {}).get('nape'))]:
        examine(doc,name,spec)
    print('PANEL_OK',digest(record),len(bpy.data.objects),digest(bpy.data.filepath),flush=True)


def examine(doc,name,light):
    obj=bpy.data.objects.get(name)
    assert name not in bpy.data.scenes[PHOTO].view_layers[0].objects
    if light is None:
        assert obj is None
    else:
        assert doc['pair']['accepted'] and obj is not None and obj.type=='LIGHT'
        assert obj.name in bpy.data.scenes[TARGET].view_layers[0].objects
        assert [c.name for c in obj.users_collection]==[studio.LIGHTS]
        assert not obj.hide_render and not obj.hide_viewport and not obj.visible_transmission
        assert obj.data.type=='AREA' and obj.data.shape==light.get('shape','RECTANGLE')
        assert abs(obj.data.spread-light.get('spread',np.pi))<1.e-6
        point=Vector(light['focus'])-obj.matrix_world.translation
        forward=obj.matrix_world.to_quaternion() @ Vector((0,0,-1))
        assert point.normalized().dot(forward)>.999998
        np.testing.assert_allclose([*obj.matrix_world.translation,*obj.data.color,obj.data.size,
            obj.data.size_y,obj.data.energy],[*light['position'],*light['color'],*light['size'],
            light['watts']],atol=1.e-6,rtol=1.e-6)


verify(Path(sys.argv[sys.argv.index('--')+2]))
