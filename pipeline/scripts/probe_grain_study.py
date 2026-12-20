"""Fixed 4K sensor crops. Disentangle renderer, lens and fitted surface without resampling."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import read,write,digest
from scripts import scene
from scripts.build_skin_material import MAIN
from scripts.macro_focus import survey
from scripts.render import shot
from scripts.plates import border


def run(folder):
    doc=folder/'plan.json'
    plan=read(doc)
    if plan['scene']!=digest(bpy.data.filepath):
        raise ValueError('Scene checksum mismatch')
    opt=plan['config']
    bpy.context.view_layer.update()
    focus=survey(('skin',))['skin']
    nodes=bpy.data.objects[MAIN].data.materials[0].node_tree.nodes
    normal=nodes['Detail + pores'].inputs[0]
    pits=nodes['Pore strength'].inputs[1]
    levels=normal.default_value,pits.default_value
    with shot('skin',opt['width'],opt['samples']) as s:
        r=s.render
        cc=s.cycles
        r.use_border=True
        r.use_crop_to_border=True
        r.use_persistent_data=True
        r.image_settings.color_depth='16'
        r.image_settings.color_mode='RGB'
        cc.use_animated_seed=False
        dof=s.camera.data.dof
        for k,box in enumerate(opt['regions']):
            l,t,m,b=border(r.resolution_x,r.resolution_y,box)
            r.border_min_x,r.border_min_y=0.,0.
            r.border_max_x,r.border_max_y=m,b
            r.border_min_x,r.border_min_y=l,t
            for name in opt['observations']:
                dof.use_dof=name in ('studio','calibrated')
                entry=focus['baseline'] if name=='studio' else focus
                dof.focus_distance=entry['focus_m']
                dof.aperture_fstop=entry['f_stop']
                cc.use_adaptive_sampling=dof.use_dof
                cc.use_denoising=name in ('denoised','studio','calibrated')
                cc.samples=opt['quick'] if dof.use_dof else opt['samples']
                normal.default_value=0. if name=='no_micro' else levels[0]
                pits.default_value=0. if name in ('no_micro','film_only') else levels[1]
                bpy.context.view_layer.update()
                for seed in opt['seeds']:
                    cc.seed=seed
                    path=folder/f'{k}_{name}_{seed}.png'
                    rec=path.with_suffix('.json')
                    params=dict(plan=digest(doc),seed=seed,mode=name,crop=box,
                             sensor=r.resolution_x,lens=s.camera.data.lens,dof=dof.use_dof,
                             samples=cc.samples,denoised=cc.use_denoising,adaptive=cc.use_adaptive_sampling,
                             pupil=dof.aperture_fstop,focus=dof.focus_distance,base=normal.default_value,
                             pits=pits.default_value,filter=cc.denoiser,transform=s.view_settings.view_transform)
                    if path.exists() and rec.exists():
                        row=read(rec)
                        if row['exposure']!=params or row['sha']!=digest(path):
                            raise ValueError('Unregistered macro exposure')
                        if row['device']==cc.device:
                            continue
                        raise ValueError('Changed grain study device')
                    tmp=path.with_suffix('.partial.png')
                    scene.render(tmp)
                    write(rec,dict(exposure=params,device=cc.device,sha=digest(tmp)))
                    tmp.replace(path)
                    print('Paired macro crop',path.name,flush=True)
        write(folder/'done.json',dict(plan=digest(doc),device=cc.device,focus=focus))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]).resolve())
