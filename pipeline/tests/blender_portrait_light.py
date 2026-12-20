import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from scripts import scene
import bpy
scene.reset()
cfg={'calibrated':[dict(position=[0,-.8,.13],target=[0,-.09,.05],diameter=.18,energy=1.,color=[1,1,1])],
     'show_lamps':True}
scene.ref_light(cfg)
a=bpy.data.objects['Recovered • 00']
assert a.visible_transmission
scene.catchlights([[[0,-.68,.13],.054,.012,.285,True]])
k=bpy.data.objects['Eyelight • 00']
assert k.visible_glossy and not k.visible_diffuse and k.visible_transmission
print('PASS ocular reflection')
