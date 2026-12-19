"""Render individual unit responses of the actual matched Cycles lighting setup."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import CP

folder=Path(bpy.data.filepath).parent/'light_probes'
folder.mkdir(parents=True,exist_ok=True)
s=bpy.context.scene
scene.device()
scene.quality(12,.018)
s.render.image_settings.color_depth='16'
s.render.resolution_percentage=55
s.render.use_persistent_data=True
lamps={'key':'Overhead','fill':'Fill','edge':'Edge'}
background=s.world.node_tree.nodes['Ambient'].inputs[1]
bounce=background.default_value
energy={k:bpy.data.objects[name].data.energy for k,name in lamps.items()}
for group in [*lamps,'bounce']:
    for k,name in lamps.items():
        bpy.data.objects[name].data.energy=energy[k] if k==group else 0
    background.default_value=bounce if group=='bounce' else 0
    scene.render(folder/(group+'.png'))
