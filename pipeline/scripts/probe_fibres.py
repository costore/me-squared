"""Measure occlusion by hiding named native hair systems in a disposable Cycles session."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene


def capture(output,regions):
    scene.device()
    targets=[o for o in bpy.data.objects if o.type=='CURVES' and o.get('region') in regions]
    if not targets:
        raise ValueError('No matching Curves')
    for o in targets:
        o.hide_render=True
    bpy.context.scene.render.image_settings.color_depth='16'
    scene.render(output)


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    capture(Path(args[0]),args[1:])
