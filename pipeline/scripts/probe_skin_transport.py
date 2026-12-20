"""Non-destructive linear Cycles passes with a neutral material and a second measured light rig."""
import sys,bpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.common import read,digest
from scripts.skin_transport import publish
from scripts import scene
from scripts.probe_spatial import controls,apply
from scripts.build_skin_material import MAIN


def lighting(s,settings):
    for obj in list(s.objects):
        if obj.type=='LIGHT' or obj.get('lighting_only') or obj.get('measured_lens_reflection'):
            obj.hide_render=True
    scene.environment(settings['environment'])
    s.world.node_tree.nodes['Ambient'].inputs[0].default_value=(.94,.962,1.,1.)
    for name,(p,size,e,tint) in settings['lamps'].items():
        lamp=scene.area('Check • '+name,p,(0.,-.048,.028),size[0] if isinstance(size,list) else size,
                        e,tint)
        if isinstance(size,list):
            lamp.data.shape='RECTANGLE'
            lamp.data.size_y=size[1]
        lamp.visible_transmission=False


def run(lab,indices):
    plan=lab/'request.json'
    spec=read(plan)
    opt=spec['settings']
    if spec['model']!=digest(bpy.data.filepath):
        raise ValueError('Different reference model')
    dev=scene.device()
    s=bpy.context.scene
    if spec['rig']=='portrait':
        lighting(s,opt)
    r=s.render
    if [r.resolution_x,r.resolution_y]!=spec['resolution'] or r.resolution_percentage!=100:
        raise ValueError('Unexpected physical camera')
    s.cycles.samples=opt['samples']
    s.cycles.seed=opt['seed']
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=True
    r.use_persistent_data=True
    r.image_settings.file_format='OPEN_EXR'
    r.image_settings.exr_codec='ZIP'
    r.image_settings.color_mode='RGB'
    r.image_settings.color_depth='16'
    r.use_border=True
    r.use_crop_to_border=False
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=spec['border']
    m=bpy.data.objects[MAIN].data.materials[0]
    handles=controls(m)
    tree=m.node_tree
    mix=tree.nodes.new('ShaderNodeMixRGB')
    link=tree.links.new
    t=handles[0].node.inputs[0]
    link(t.links[0].from_socket,mix.inputs[1])
    mix.inputs[2].default_value=(*opt['neutral'],1.)
    link(mix.outputs[0],t)
    pore=tree.nodes['Pore strength'].inputs[1]
    base=pore.default_value
    for i in indices:
        file=lab/f'{i:02d}.exr'
        step=spec['steps'][i]
        mix.inputs[0].default_value=float(step['reference'])
        apply(handles,np.asarray(step['gain']))
        pore.default_value=base*step['gain'][6]
        bpy.context.view_layer.update()
        temp=file.with_suffix('.partial.exr')
        scene.render(temp)
        publish(temp,file,dict(number=i,stamp=digest(plan),sha=digest(temp),scene=spec['model'],
             rig=spec['rig'],camera=[s.camera.data.lens,*[list(t) for t in s.camera.matrix_world]],
             crop=spec['crop'],device=dev))
        print('Radiometric control',spec['rig'],i,flush=True)


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    run(Path(args[0]),list(map(int,args[1:])))
