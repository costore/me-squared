"""Pairs of physical head renders without the frames under a captured and an alternate light."""
from pathlib import Path
import sys,bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene
from scripts.common import read,write,digest
from scripts.skin_transport import publish
from scripts.labial_light import install
from scripts.probe_skin_transport import lighting


def take(lab,light,indices):
    document=lab/'projection.json'
    d=read(document)
    if d['model']!=digest(bpy.data.filepath):
        raise ValueError('Unexpected active skin')
    group=bpy.data.collections[d['group']]
    if group.hide_render or len(group.all_objects)<2:
        raise ValueError('Already missing frames')
    group.hide_render=True
    cam=bpy.context.scene
    device=scene.device()
    if light=='portrait':
        lighting(cam,d['rig'])
        cam.view_settings.exposure=0.
        cam.view_settings.gamma=1.
    cam.cycles.use_animated_seed=False
    cam.cycles.seed=d['seed']
    cam.cycles.samples=d['samples']
    cam.cycles.use_adaptive_sampling=False
    cam.cycles.use_denoising=True
    r=cam.render
    r.resolution_x,r.resolution_y=d['size']
    r.resolution_percentage=100
    r.use_border=True
    r.use_crop_to_border=False
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=d['border']
    r.use_persistent_data=True
    r.image_settings.file_format='PNG'
    r.image_settings.color_mode='RGB'
    r.image_settings.color_depth='16'
    bpy.context.view_layer.update()
    camera=[cam.camera.data.lens,*[list(row) for row in cam.camera.matrix_world]]
    for i in indices:
        place=lab/'tests'/str(i)
        place.mkdir(parents=True,exist_ok=True)
        if i:
            install(place,d['maps'][i])
        bpy.context.view_layer.update()
        dest=place/(light+'.png')
        tmp=place/(light+'.partial.png')
        scene.render(tmp)
        publish(tmp,dest,dict(model=d['model'],settings=digest(document),index=i,light=light,device=device,
                sha=digest(tmp),camera=camera,crop=d['crop'],resolution=d['size']))
        print('Naked frame footprint',light,i,device,flush=True)


if __name__=='__main__':
    path,rig,*arguments=sys.argv[sys.argv.index('--')+1:]
    take(Path(path),rig,list(map(int,arguments)))
