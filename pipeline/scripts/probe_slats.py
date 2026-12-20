"""Use border renders of the actual eye materials and lens stack. No changes persist in the portrait."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import ROOT,read,write
from scripts.probe_glints import border


def render(folder):
    s=bpy.context.scene
    device=scene.device()
    lamps=read(folder/'lamps.json')['lights']
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.exr_codec='ZIP'
    s.cycles.samples=read(ROOT/'configs/slats.json')['probe_samples']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=False
    s.render.use_persistent_data=True
    border(s)
    def one(name):
        path=folder/(name+'.exr')
        if not path.exists():
            tmp=folder/(name+'.part.exr')
            scene.render(tmp)
            tmp.replace(path)
    one('base')
    s.world.node_tree.nodes['Reflected studio'].inputs['Strength'].default_value=0.
    s.world.node_tree.nodes['Ambient'].inputs['Strength'].default_value=0.
    for lamp in bpy.data.collections['07 • Reference lights'].objects:
        lamp.hide_render=True
    for i,item in enumerate(lamps):
        obj=scene.area('Reflector'+str(i),item['position'],(0.,-.09,.033),
                       item['width'],item['energy'],(.89,.958,1.))
        obj.data.shape='RECTANGLE'
        obj.data.size_y=item['height']
        obj.rotation_euler.rotate_axis('Z',math.radians(item['roll_deg']))
        obj.visible_diffuse=False
        obj.visible_glossy=True
        obj.visible_transmission=True
        one(str(i))
        obj.hide_render=True
    write(folder/'complete.json',dict(count=len(lamps),device=device))


if __name__=='__main__':
    render(Path(sys.argv[sys.argv.index('--')+1]))
