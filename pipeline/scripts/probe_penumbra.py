"""Cycles scene-linear transfer with a fixed reflection environment, sampled at actual camera rays."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import read,write,digest
from scripts import scene


def sample(folder):
    table=read(folder/'layout.json')
    if table['parent_sha']!=digest(Path(bpy.data.filepath)):
        raise ValueError('Light sweep is bound to a different surface')
    cfg=table['cfg']
    s=bpy.context.scene
    device=scene.device()
    s.render.resolution_percentage=cfg['resolution_pct']
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.exr_codec='ZIP'
    s.render.use_persistent_data=True
    s.cycles.samples=cfg['probe_samples']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=cfg['denoise_probes']
    # Hold all off-camera reflection cards and ocular highlights fixed.
    for obj in bpy.data.collections['07 • Reference lights'].objects:
        if not obj.name.startswith('Eyelight'):
            obj.hide_render=True
    sky=s.world.node_tree.nodes['Ambient']
    sky.inputs[0].default_value=(1.,1.,1.,1.)
    sky.inputs[1].default_value=0.
    key=scene.area('Lighting test',(0.,-.681,.527),(0.,-.078,.021),.43,.0)
    key.visible_transmission=False
    for i,light in enumerate([None]+table['lights']):
        target=folder/('fixed.exr' if light is None else light['path'])
        if target.is_file():
            continue
        key.data.energy=0.
        sky.inputs[1].default_value=0.
        if light is None:
            pass
        elif light['position'] is None:
            sky.inputs[1].default_value=light['energy']
        else:
            key.location=light['position']
            scene.point_at(key,light['target'])
            key.data.shape='DISK'
            key.data.size=light['diameter']
            key.data.energy=light['energy']
        partial=target.with_name(target.stem+'.partial.exr')
        scene.render(partial)
        partial.replace(target)
        print('Probe',i,'of',len(table['lights']),target.name,flush=True)
    write(folder/'complete.json',dict(layout_sha=digest(folder/'layout.json'),device=device,
                  count=len(table['lights'])+1))


if __name__=='__main__':
    sample(Path(sys.argv[sys.argv.index('--')+1]))
