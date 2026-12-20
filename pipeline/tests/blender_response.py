"""Run in a clean Blender after saving the edition, including the independent rest file."""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.response_sync import PAIRED

first,second=(bpy.data.scenes[name] for name in ('01 • Portrait','02 • Photo match'))
assert second.camera.name=='Camera • reference'
assert first.camera.name!=second.camera.name and first.world!=second.world
assert second.view_settings.view_transform=='Standard' and second.view_settings.look=='None'
assert len(first['response_source'])==64 and first['response_source']==second['response_source']
for k in PAIRED:
    v=getattr(second.view_settings,k)
    assert math.isfinite(v)
    assert first['initial_capture_'+k]==second['initial_capture_'+k]
    assert abs(v-second['capture_'+k])<2.e-6 and abs(v-first['capture_'+k])<2.e-6
assert abs(first.view_settings.gamma-1.)<2.e-6
print('RESPONSE_OK',second['version'],second.view_settings.gamma,second.view_settings.exposure,second['response_source'])
