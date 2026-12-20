"""Calibrate direct and scattered light at a second set of physical source locations."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import ROOT,read,write


def measure(folder):
    cfg=read(ROOT/'configs/restoration.json')['cast']
    spec=read(folder/'sources.json')
    s=bpy.context.scene
    scene.device()
    scene.quality(cfg['samples'],.018)
    s.render.resolution_percentage=cfg['size_percent']
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.exr_codec='ZIP'
    s.render.use_persistent_data=True
    for lamp in bpy.data.collections['07 • Reference lights'].objects:
        lamp.hide_render=True
    env=s.world.node_tree.nodes['Ambient']
    env.inputs[1].default_value=0.
    lamp=scene.area('Occluder • sample',(0.,-.72,.52),(0.,-.07,.02),.12,1.)
    lamp.visible_transmission=False
    for index,source in enumerate(spec):
        if source['position'] is not None:
            lamp.location=source['position']
            scene.point_at(lamp,source['target'])
            lamp.data.energy=source['energy']
            lamp.data.color=source['color']
            lamp.data.size=source['diameter']
            env.inputs[1].default_value=0.
        else:
            lamp.data.energy=0.
            env.inputs[0].default_value=(*source['color'],1.)
            env.inputs[1].default_value=source['energy']
        target=folder/f'{index:02d}.exr'
        if not target.is_file():
            scene.render(target)
    write(folder/'complete.json',spec)


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
