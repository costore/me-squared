"""Measure scene-linear reflectance from calibrated emitter directions in Cycles."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import ROOT,read,write

mode=sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else 'illumination'
CONFIG=read(ROOT/'configs'/(mode+'.json'))
s=bpy.context.scene
dest=Path(bpy.data.filepath).parent/('dome' if mode=='illumination' else mode)
dest.mkdir(exist_ok=True,parents=True)
scene.device()
scene.quality(CONFIG['samples'],.022)
s.render.image_settings.file_format='OPEN_EXR'
s.render.image_settings.color_depth='16'
s.render.image_settings.exr_codec='ZIP'
s.render.resolution_percentage=CONFIG['scale_percent']
s.render.use_persistent_data=True
for obj in bpy.data.collections['07 • Reference lights'].objects:
    obj.hide_render=True
ambient=s.world.node_tree.nodes['Ambient']
ambient.inputs[0].default_value=(1.,1.,1.,1.)
ambient.inputs[1].default_value=0.
focus=(0.,-.066,.033)
light=scene.area('Probe • calibrated',(0.,-.28,.59),focus,.5,CONFIG['energy'],CONFIG['warmth'])
groups=[]
for index,(az,el,diameter) in enumerate(CONFIG['angles']):
    a=math.radians(az)
    b=math.radians(el)
    direction=[math.cos(b)*math.sin(a),-math.cos(b)*math.cos(a),math.sin(b)]
    pos=[u+CONFIG['radius']*v for u,v in zip(focus,direction)]
    light.location=pos
    scene.point_at(light,focus)
    light.data.size=diameter
    filename=f'{index:02d}.exr'
    groups.append(dict(path=filename,position=pos,target=focus,diameter=diameter,
                  azimuth=az,elevation=el,energy=CONFIG['energy'],color=CONFIG['warmth']))
    if not (dest/filename).is_file():
        scene.render(dest/filename)
light.data.energy=0.
ambient.inputs[1].default_value=CONFIG['ambient']
groups.append(dict(path='ambient.exr',position=None,color=[1.,1.,1.],energy=CONFIG['ambient']))
if not (dest/'ambient.exr').is_file():
    scene.render(dest/'ambient.exr')
write(dest/'basis.json',groups)
