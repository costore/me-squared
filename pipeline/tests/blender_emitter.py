"""Check the physical emitter in a freshly opened edit, high mesh or neutral file."""
import sys
from pathlib import Path
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,digest
from scripts.probe_eye_source import LAMPS,close,TARGET,PHOTO


def verify(record):
    report=read(record)
    lamp=report['chosen'] or report['basis']
    assert (report['chosen'] is not None)==(report['reason']=='confirmed')
    assert bpy.context.scene.name==TARGET and bpy.context.scene['version']==report['version']
    name=LAMPS[report['light']]
    obj=bpy.data.objects.get(name)
    if lamp is None:
        assert obj is None
    else:
        assert obj is not None and obj.type=='LIGHT' and not obj.hide_render and obj.get('eye_panel')
        assert obj.name in bpy.context.view_layer.objects
        assert not any(obj.name in layer.objects for layer in bpy.data.scenes[PHOTO].view_layers)
        d=obj.data
        assert d.type=='AREA' and d.shape==lamp.get('shape','RECTANGLE')
        assert close([d.size,d.size_y],lamp['size']) and close(obj.matrix_world.translation,lamp['location'])
        assert abs(d.energy-lamp['power'])<=1.e-5 and close(d.color,lamp['color'])
        assert obj.visible_transmission==lamp.get('transmit',True)
    print('EMITTER_OK',digest(record),len(bpy.data.objects),digest(bpy.data.filepath),flush=True)


verify(Path(sys.argv[-1]))
