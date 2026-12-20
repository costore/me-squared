"""Look through the fitted lenses at the displaced lid, isolating film and lashes."""
from pathlib import Path
import sys,bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read
from scripts.probe_mapping import measure


def trace(folder):
    plan=read(folder/'source.json')
    r=bpy.context.scene.render
    r.use_border=True
    r.use_crop_to_border=False
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=plan['window']
    for side in 'RL':
        for name in ('Tear line.film.','Tear line.'):
            film=bpy.data.objects.get(name+side)
            if film:
                film.hide_render=True
    measure(folder)


if __name__=='__main__':
    trace(Path(sys.argv[sys.argv.index('--')+1]))
