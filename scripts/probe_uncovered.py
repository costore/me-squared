"""Capture true skin UV and hair visibility, with only the spectacle collection removed."""
from pathlib import Path
import sys,bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import probe_mapping
from scripts.common import read,write


def run(area):
    label=read(area/'source.json')['without']
    frames=bpy.data.collections[label]
    visible=[obj.name for obj in frames.all_objects if not obj.hide_render]
    if len(visible)<2 or frames.hide_render:
        raise ValueError('No frame in source')
    frames.hide_render=True
    bpy.context.view_layer.update()
    probe_mapping.measure(area)
    path=area/'valid.json'
    write(path,dict(read(path),hidden=label,items=len(visible),parts=visible))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
