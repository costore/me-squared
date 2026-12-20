"""Run from Blender --background with one saved daylight trial as the active blend."""
from pathlib import Path
import sys
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import digest,read
from scripts.probe_ambient_portrait import state

asset=Path(bpy.data.filepath)
receipt=read(asset.with_name('exposure.json'))
expected=receipt['state']
assert receipt['model']==digest(asset)
assert expected['name'] in bpy.data.scenes, 'Missing calibration scene in '+str(asset)
observed=bpy.data.scenes[expected['name']]
bpy.context.window.scene=observed
bpy.context.view_layer.update()
actual=state(observed)
assert expected==actual,[k for k in actual if actual[k]!=expected[k]]
assert observed.use_fake_user and all(i.packed_file for i in bpy.data.images if i.source=='FILE')
print('Retained',observed.name,observed.world.name)
