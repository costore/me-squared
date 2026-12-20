"""Directly measure spectral transfer of reverse-traced window apertures in Cycles."""
from pathlib import Path
import sys
import bpy

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene
from scripts.detailed import windows
from scripts.common import read,digest,write


def render(folder):
    path=folder/'panels.json'
    info=read(path)
    if digest(bpy.data.filepath)!=info['scene']:
        raise ValueError('Different measured geometry for window apertures')
    handles=windows(info['form'])
    device=scene.device()
    s=bpy.context.scene
    s.cycles.seed=info['seed']
    s.cycles.use_adaptive_sampling=False
    s.cycles.samples=info['samples']
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.exr_codec='ZIP'
    s.render.use_persistent_data=True
    s.render.use_border=True
    s.render.use_crop_to_border=False
    w,h=info['wh']
    a,b,c,d=info['box']
    s.render.border_min_x=max(0.,(a-9)/w)
    s.render.border_max_x=min(1.,(c+9)/w)
    s.render.border_min_y=max(0.,1.-(d+9)/h)
    s.render.border_max_y=min(1.,1.-(b-9)/h)
    frames=[]
    for j in range(len(handles)+1):
        target=folder/('%02d.exr'%j)
        if not target.is_file():
            for i,node in enumerate(handles):
                node.default_value=info['form']['panels'][i]['radiance'] if j==i+1 else 0.
            partial=target.with_suffix('.part.exr')
            scene.render(partial)
            partial.replace(target)
        frames.append(digest(target))
        print('Window basis',j,len(handles),flush=True)
    write(folder/'measurements.json',dict(schedule=digest(path),device=device,hashes=frames))


if __name__=='__main__':
    render(Path(sys.argv[sys.argv.index('--')+1]))
