"""Check optical settings on Cycles itself, including a save/reopen."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import bpy,tempfile
from scripts.probe_sensor import setup

with tempfile.TemporaryDirectory() as path:
    s=bpy.context.scene
    setup(s,dict(width=1.06,shape='THICK'))
    target=str(Path(path)/'test.blend')
    bpy.ops.wm.save_as_mainfile(filepath=target)
    bpy.ops.wm.open_mainfile(filepath=target)
    s=bpy.context.scene
    assert s.cycles_curves.shape=='THICK' and s.cycles.pixel_filter_type=='BLACKMAN_HARRIS'
    assert abs(s.cycles.filter_width-1.06)<1.e-5
    assert abs(s.render.filter_size-1.06)<1.e-5
print('SENSOR_OK')
