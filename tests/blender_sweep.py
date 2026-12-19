"""Measure consistency through the rim over the backdrop from the same oblique camera."""
import sys
from pathlib import Path
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene
from scripts.render import shot
from scripts.studio_sweep import install


def capture(folder):
    folder.mkdir(parents=True,exist_ok=True)
    s=bpy.context.scene
    scene.device()
    with shot('left45',1340,62):
        s.render.use_persistent_data=True
        s.render.use_border=True
        s.render.use_crop_to_border=False
        s.render.border_min_x=.012
        s.render.border_max_x=.267
        s.render.border_min_y=.369
        s.render.border_max_y=.614
        spec=bpy.data.collections['05 • Spectacles']
        for idx,label in enumerate(('before','corrected','clear')):
            if idx==1:
                ob=install(s)
                assert not ob.visible_shadow and not ob.visible_diffuse and ob.visible_transmission
                assert ob.users_collection[0].name=='08 • Studio' or 'Studio' in ob.users_collection[0].name
            if idx==2:
                spec.hide_render=True
            target=folder/(label+'.png')
            if not target.exists():
                temp=target.with_suffix('.partial.png')
                scene.render(temp)
                temp.replace(target)


if __name__=='__main__':
    capture(Path(sys.argv[sys.argv.index('--')+1]))
