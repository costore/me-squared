"""Reopen pilot, preserve radiometry and lens, then render true Cycles borders."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from scripts import editorial_plate as ep,scene,plates,studio
from scripts.common import write,read,digest
from scripts.probe_editorial import points


def inspect(s,doc):
    full=doc['full']
    camera=s.camera
    lens=camera.data
    dof=lens.dof
    trial=doc['trial']
    ref=doc['measurement']['camera']
    lamps={o.name:o for o in bpy.data.collections[studio.LIGHTS].objects
           if o.type=='LIGHT' and not o.hide_render}
    for light in trial['lights']:
        o=lamps['Portrait • '+light['name']]
        if (not np.allclose(o.location,light['where'],rtol=1.e-6) or
                not np.isclose(o.data.energy,light['w'],rtol=1.e-6) or
                not np.allclose(o.data.color,light['rgb'],rtol=1.e-6) or
                not np.allclose([o.data.size,o.data.size_y],light['size'],rtol=1.e-6)):
            raise ValueError('Physical lamp mismatch')
    if (s.name!='01 • Portrait' or s['Studio trial']!=trial['key']
            or not dof.use_dof or s.render.resolution_percentage!=100
            or s.view_settings.look!=ref['look'] or s.view_settings.view_transform!=ref['response']
            or not np.isclose(s.view_settings.exposure,trial['exposure'],atol=1.e-6)
            or not np.allclose(camera.matrix_world,ref['matrix'],atol=1.e-7)
            or not s.cycles.use_denoising or s.cycles.seed!=full['seed']
            or abs(dof.aperture_fstop-trial['aperture'])>.00001 or s.render.use_border
            or s.render.image_settings.color_depth!='16' or bpy.data.libraries
            or any(i.source=='FILE' and not i.packed_file for i in bpy.data.images)):
        raise ValueError('Changed film response or camera')
    iris={}
    for k in 'RL':
        uv=world_to_camera_view(s,camera,Vector(points('Iris.'+k).mean(0)))
        iris[k]=[uv.x,1.-uv.y]
    values=dict(near=s['Focus target'].split('.')[-1],iris=iris,lights=len(lamps),
        glasses=not s.view_layers[0].layer_collection.children['05 • Spectacles'].exclude,
        focal_mm=lens.lens,focus_mm=dof.focus_distance*1000.,mm=1000.*ref['distance_m'],
        width=s.render.resolution_x,height=s.render.resolution_y,samples=s.cycles.samples)
    return dict(actual=values,projection=ep.projection(trial,doc['measurement'],values))


def run(folder,tasks):
    d=read(folder/'plan.json')
    if d['worker']!=digest(__file__) or d['full']!=ep.FULL:
        raise ValueError('Stale shot worker')
    s=bpy.context.scene
    full=d['full']
    out=folder/(d['label']+'.blend')
    marker=folder/'rig.json'
    if tasks==['save']:
        if digest(bpy.data.filepath)!=d['measurement']['model']:
            raise ValueError('Changed pilot file')
        s.render.resolution_x=full['width']
        s.render.resolution_y=full['height']
        s.render.use_border=False
        s.render.use_crop_to_border=False
        s.render.filepath='//'+d['label']+'.png'
        c=s.cycles
        c.samples=full['spp']
        c.use_adaptive_sampling=True
        c.adaptive_threshold=full['threshold']
        c.adaptive_min_samples=full['min_spp']
        c.seed=full['seed']
        c.use_animated_seed=False
        c.device='CPU'
        bpy.context.view_layer.update()
        state=inspect(s,d)
        bpy.context.preferences.filepaths.save_version=0
        scene.save(out,pack=False)
        write(marker,dict(sha256=digest(out),source=digest(folder/'plan.json'),**state))
        print('Ready for 4096 exposure',state)
        return
    meta=read(marker)
    if (digest(bpy.data.filepath)!=meta['sha256'] or digest(folder/'plan.json')!=meta['source']
        or inspect(s,d)['actual']!=meta['actual']):
        raise ValueError('Reopened file has changed')
    device=scene.device()
    manifest=read(folder/'manifest.json')
    if manifest['request']['source']!=meta['sha256']:
        raise ValueError('Changed shot list')
    w,h=manifest['resolution']
    for k in map(int,tasks):
        task=manifest['tiles'][k]
        image=folder/f'{k:03d}.png'
        plan=dict(**manifest['request'],tile=task)
        if plates.fresh(image,plan):
            continue
        r=s.render
        r.use_border=r.use_crop_to_border=True
        r.border_min_x,r.border_min_y,r.border_max_x,r.border_max_y=plates.border(w,h,task['box'])
        dest=image.with_suffix('.partial.png')
        start=time.monotonic()
        scene.render(dest)
        dest.replace(image)
        write(image.with_suffix('.json'),dict(request=plan,device=device,
              sha256=digest(image),seconds=time.monotonic()-start))
        print('Tile committed',k,device,flush=True)


if __name__=='__main__':
    folder,*tasks=sys.argv[sys.argv.index('--')+1:]
    run(Path(folder),tasks)
