"""Run from a published .blend. Require a compact iris virtual image."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.macro_focus import survey
bpy.context.view_layer.update()
o=survey()
for label,ds in o.items():
    print('Survey',label,ds)
    assert ds['samples']>190
    assert ds['median_px']<ds['baseline_median_px']
iris=o['eye']
depths=iris['depths']
assert depths[-2]-depths[1]<.006, 'Corneal conjugates are unstable across the pupil'
assert .0002<iris['focus_m']-iris['baseline']['focus_m']<.005
print('FOCUS_OK')
