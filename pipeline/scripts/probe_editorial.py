"""Editable portrait lighting, focused at the geometric iris plane without changing gaze."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from scripts import scene,studio,studio_sweep,editorial as e
from scripts.common import digest,read,write


def points(name):
    obj=bpy.data.objects[name]
    return np.array([obj.matrix_world@v.co for v in obj.data.vertices],float)


def design(s,trial,meta):
    opt=meta['camera']
    if (s.name!='01 • Portrait' or s.camera.name!='Portrait • front'
          or len(bpy.data.scenes)!=2 or not s.view_layers[0].layer_collection.children[studio.REF].exclude):
        raise ValueError('Expected the current editable portrait')
    side=trial['near']
    pupils={k:points('Iris.'+k) for k in 'RL'}
    cam=studio.new_camera('Study '+trial['key'],trial['azimuth'],trial['elevation'],trial['lens'],
              trial['distance'],trial['target'],trial['aperture'])
    cam.data.passepartout_alpha=1.
    cam.data.dof.aperture_blades=opt['aperture_blades']
    cam.data.sensor_height=opt['height_mm']
    s.camera=cam
    bpy.context.view_layer.update()
    pos=np.array(cam.location)
    direction=pos-trial['target']
    fixed=e.focus(pos,direction,pupils[side],trial['offset'])
    cam.data.dof.focus_distance=fixed
    s.view_settings.exposure=trial['exposure']
    s.view_settings.gamma=1.
    s.render.resolution_x=round(opt['edge']*opt['aspect'])
    s.render.resolution_y=opt['edge']
    s.render.resolution_percentage=100
    s.render.use_border=False
    s.render.image_settings.file_format='PNG'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.color_mode='RGB'
    s.render.film_transparent=False
    s.render.filepath='//portrait.png'
    cfg=bpy.data.collections[studio.LIGHTS]
    for old in list(cfg.objects):
        if old.type=='LIGHT':
            old.hide_render=True
            old.hide_viewport=True
    for item in trial['lights']:
        light=scene.area('Portrait • '+item['name'],item['where'],meta['subject'],
                         item['size'][0],item['w'],item['rgb'],studio.LIGHTS)
        light.hide_select=True
        light.data.shape='RECTANGLE'
        light.data.size_y=item['size'][1]
    s.view_layers[0].layer_collection.children['05 • Spectacles'].exclude=not trial['glasses']
    world=s.world.node_tree.nodes
    world['Ambient'].inputs[1].default_value=trial['ambient']
    gradient=world['Backdrop'].inputs['Color'].links[0].from_node.color_ramp
    for stop,tint in zip(gradient.elements,trial['gradient'],strict=True):
        stop.color=(*tint,1.)
    studio_sweep.update(s)
    bpy.context.view_layer.update()
    s['Studio trial']=trial['key']
    s['Focus target']='Iris.'+side
    data={}
    for label,v in pupils.items():
        p=world_to_camera_view(s,cam,Vector(v.mean(0)))
        actual=e.focus(pos,direction,v,0.)
        data[label]=dict(center=[p.x,1.-p.y],depth_m=actual,
              defocus_estimate_px_4096=e.defocus(actual,fixed,trial['lens'],trial['aperture'],4096))
    if data[side]['depth_m']>=data['R' if side=='L' else 'L']['depth_m']:
        raise ValueError('Focus is not on the near iris')
    return dict(iris=data,distance_m=fixed,near=side,look=s.view_settings.look,
           matrix=[list(v) for v in cam.matrix_world],response=s.view_settings.view_transform)


def run(folder):
    doc=folder/'plan.json'
    spec=read(doc)
    s=bpy.context.scene
    if (digest(bpy.data.filepath)!=spec['source'] or spec['worker']!=digest(Path(__file__))
             or s['version']!=spec['version']):
        raise ValueError('Invalid starting scene')
    state=design(s,spec['trial'],spec)
    device=scene.device()
    c=s.cycles
    c.samples=spec['camera']['preview_samples']
    c.use_adaptive_sampling=False
    c.seed=spec['camera']['control_seed']
    c.use_animated_seed=False
    c.use_denoising=True
    c.denoiser='OPENIMAGEDENOISE'
    bpy.context.preferences.filepaths.save_version=0
    scene.save(folder/'portrait.blend',pack=False)
    if any(i.source=='FILE' and not i.packed_file for i in bpy.data.images):
        raise ValueError('Trial lost a packed texture')
    photo=folder/'portrait.partial.png'
    scene.render(photo)
    info=dict(model=digest(folder/'portrait.blend'),image=digest(photo),spec=digest(doc),
              device=device,camera=state,spp=c.samples,source=spec['source'])
    write(folder/'exposure.json',info)
    photo.replace(folder/'portrait.png')
    print('PORTRAIT',spec['trial']['key'],state,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]).resolve())
