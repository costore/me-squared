"""Image-space transfer of measured and inferred relief under one fixed skin lens."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from mathutils import Matrix
from scripts.common import CP,write,read,digest
from scripts import scene
from scripts.render import shot
from scripts.publish import groups,layout
from scripts.build_skin_material import MAIN
from scripts.plates import border
from scripts.labial_light import install
from scripts.macro_tilt import registered


def run(folder):
    config=folder/'plan.json'
    spec=read(config)
    if spec['model']!=digest(bpy.data.filepath):
        raise ValueError('Different skin optics')
    groups(bpy.data.objects[MAIN])
    layout()
    plan=registered()
    variant=plan['candidate' if plan['qualified'] else 'incumbent']
    with shot('skin',spec['size'],spec['samples']) as s:
        r=s.render
        r.image_settings.color_depth='16'
        r.image_settings.color_mode='RGB'
        r.use_persistent_data=True
        s.camera.matrix_world=Matrix(variant['matrix'])
        dof=s.camera.data.dof
        dof.use_dof=True
        dof.focus_distance=variant['focus_m']
        dof.aperture_fstop=variant['f_stop']
        c=s.cycles
        c.use_adaptive_sampling=False
        c.use_animated_seed=False
        c.seed=spec['seed']
        r.use_border=True
        r.use_crop_to_border=True
        x,y,z,w=border(r.resolution_x,r.resolution_y,spec['rect'])
        r.border_min_x,r.border_min_y=0.,0.
        r.border_max_x,r.border_max_y=z,w
        r.border_min_x,r.border_min_y=x,y
        rows=[]
        for i,t in enumerate(spec['trials']):
            dest=folder/f'{i:03d}.png'
            rec=dest.with_suffix('.json')
            if not dest.is_file():
                if t['channels']:
                    install(CP/t['folder'],t)
                elif i:
                    raise ValueError('Missing intended relief')
                bpy.context.view_layer.update()
                temp=dest.with_suffix('.partial.png')
                scene.render(temp)
                write(rec,dict(number=i,plan=digest(config),sha=digest(temp),device=c.device,
                      lens=s.camera.data.lens,position=np.asarray(s.camera.matrix_world),
                      seed=c.seed,samples=c.samples,focus=dof.focus_distance,stop=dof.aperture_fstop,
                      denoise=c.use_denoising,channels=t['channels'],recipe=t['recipe']))
                temp.replace(dest)
                print('Skin slope',t['recipe'],flush=True)
            row=read(rec)
            if row['sha']!=digest(dest) or row['plan']!=digest(config):
                raise ValueError('Stale macro comparison')
            rows.append(row)
        write(folder/'series.json',rows)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]).resolve())
