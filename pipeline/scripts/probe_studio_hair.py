"""Ablate both rim lights in registered crops, then isolate depth of field in studio views."""
from pathlib import Path
import sys
import numpy as np
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene
from scripts.common import read,write,digest
from scripts.plates import border
from scripts.render import shot
from scripts.publish import TITLES
from scripts import studio


def run(folder):
    request=folder/'plan.json'
    plan=read(request)
    if plan['source']!=digest(bpy.data.filepath):
        raise ValueError('Portrait changed')
    o=plan['options']
    s=bpy.context.scene
    lights=bpy.data.collections[studio.LIGHTS].objects
    keys=['Strip','Kicker']
    baseline=np.array([lights[name].data.energy for name in keys])
    if not np.allclose(baseline,plan['rim']):
        raise ValueError('Unexpected original energy')
    for view,data in plan['frames'].items():
        with shot('front',data['size'][1],o['samples']) as s:
            r=s.render
            if view=='matched':
                s.camera=bpy.data.scenes[TITLES[1]].camera
            c=s.camera.data
            r.resolution_x,r.resolution_y=data['size']
            r.use_persistent_data=True
            r.use_border=True
            r.use_crop_to_border=True
            r.image_settings.color_mode='RGB'
            r.image_settings.color_depth='16'
            u,v,x,y=border(*data['size'],data['box'])
            r.border_min_x,r.border_min_y=0.,0.
            r.border_max_x,r.border_max_y=x,y
            r.border_min_x,r.border_min_y=u,v
            s.cycles.seed=o['seed']
            s.cycles.use_adaptive_sampling=False
            s.cycles.use_animated_seed=False
            default=(bool(c.dof.use_dof),float(c.dof.aperture_fstop))
            for code,strip,kicker in o['tests']:
                if view=='front' and code not in o['front_profiles']:
                    continue
                for k,e in zip(keys,baseline*[strip,kicker]):
                    lights[k].data.energy=e
                for variant,stop in o['stops'][:1 if view=='matched' else None]:
                    name=view+'-'+code+'-'+variant
                    path=folder/(name+'.png')
                    rec=path.with_suffix('.json')
                    if rec.exists() and path.is_file() and read(rec)['sha']==digest(path):
                        continue
                    c.dof.use_dof=default[0] if stop is None else bool(stop)
                    c.dof.aperture_fstop=stop if stop else default[1]
                    bpy.context.view_layer.update()
                    temp=path.with_suffix('.partial.png')
                    scene.render(temp)
                    write(rec,dict(sha=digest(temp),sensor=digest(request),device=s.cycles.device,
                             view=view,camera=[list(row) for row in s.camera.matrix_world],
                             iris=c.dof.aperture_fstop,focus=c.dof.focus_distance,
                             dof=c.dof.use_dof,energy=[lights[k].data.energy for k in keys],
                             region=data['box'],samples=s.cycles.samples,seed=s.cycles.seed))
                    temp.replace(path)
                    print('Rendered',name,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]).resolve())
