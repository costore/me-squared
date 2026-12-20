"""Reproject the two reflectance states into a studio close-up from below."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts.common import CP,read,write,digest
from scripts import scene,studio,probe_pigment_delta
from scripts.labial_light import install


def rig(folder):
    request=folder/'plan.json'
    spec=read(request)
    model=Path(bpy.data.filepath).resolve()
    s=bpy.context.scene
    if (s.camera.name!=studio.REFERENCE or spec['source']!=digest(model) or
            s['version']!=spec['parent'] or model.parent.name!=spec['parent']):
        raise ValueError('Unregistered portrait in low-angle rig')
    opt=spec['optics']
    studio.install()
    studio.select('front')
    if any(not o.hide_render for o in bpy.data.collections[studio.REF].objects):
        raise ValueError('Reference lights leaked into independent studio')
    target=scene.world(np.array(opt['focus_mm']))
    cam=studio.new_camera('Alar tissue check',0,opt['elevation'],opt['lens'],
                         opt['range_m'],target,opt['f_stop'])
    cam.data.sensor_fit='HORIZONTAL'
    cam.data.sensor_width=opt['width_mm']
    s.camera=cam
    device=scene.device()
    s.cycles.samples=opt['samples']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_animated_seed=False
    r=s.render
    r.use_persistent_data=True
    r.use_border=False
    r.image_settings.color_depth='16'
    r.resolution_x,r.resolution_y=opt['size']
    data=[]
    for variant in (0,1):
        if variant:
            install(CP/spec['trial']['folder'],spec['trial'])
        for index,angle in enumerate(opt['azimuth']):
            studio.orbit(cam,angle,opt['elevation'],opt['range_m'],target,target)
            bpy.context.view_layer.update()
            s.cycles.seed=opt['seed']+index
            key=f'{index:02d}_{variant}'
            path=folder/(key+'.png')
            info=path.with_suffix('.json')
            point=dict(camera=[list(v) for v in cam.matrix_world],lens=cam.data.lens,
                  aperture=cam.data.dof.aperture_fstop,focus=cam.data.dof.focus_distance,world=s.world.name,
                  angle=angle,device=device,version=variant,seed=s.cycles.seed,plan=digest(request))
            if not path.exists():
                part=folder/(key+'.partial.png')
                scene.render(part)
                write(info,dict(point,image=digest(part)))
                part.replace(path)
            sample=read(info)
            if dict(point,image=digest(path))!=sample:
                raise ValueError('New rig cannot use existing image')
            data.append(sample)
    write(folder/'series.json',data)


if __name__=='__main__':
    op,where=sys.argv[sys.argv.index('--')+1:]
    folder=Path(where).resolve()
    if op=='prepare':
        probe_pigment_delta.prepare(folder,'vestibule')
    elif op=='rig':
        rig(folder)
    else:
        raise ValueError('Unrecognized tissue test')
