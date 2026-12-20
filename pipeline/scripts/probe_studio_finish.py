"""Save a full editable studio and proof it again from the saved bytes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import plates,scene,studio,diffuser_nodes,render
from scripts.common import read,write,digest
from scripts.publish import TITLES


def state(plan):
    s=bpy.context.scene
    photo=bpy.data.scenes[TITLES[1]]
    if (s.name!=TITLES[0] or s.camera.name!='Portrait • front'
          or s.get('version')!=plan['version'] or s.use_nodes
          or bpy.data.collections[render.GLASSES].hide_render
          or not photo.view_layers[0].layer_collection.children[studio.LIGHTS].exclude
          or s.view_layers[0].layer_collection.children[studio.LIGHTS].exclude):
        raise ValueError('Wrong starting view or shared lamp state')
    lamps={l.name:l for l in s.view_layers[0].objects if l.type=='LIGHT' and not l.hide_render}
    if set(lamps)!=set(plan['lights']) or s.world==photo.world:
        raise ValueError('Expected independent lights and worlds')
    for k in plan['adjust']:
        lamp=lamps[k]
        if not lamp.visible_glossy or not lamp.get('eye_panel') or lamp.data.users!=1:
            raise ValueError('Lamp hidden or shared '+k)
    def camera(cam):
        return [list(map(list,cam.matrix_world)),cam.data.lens,cam.data.dof.focus_distance,
            cam.data.dof.aperture_fstop,cam.data.dof.use_dof]
    def settings(s):
        v=s.view_settings
        return [s.world.name,s.camera.name,v.exposure,v.gamma,v.view_transform,v.look]
    return dict(power={k:[l.data.energy,list(l.data.color),list(l.location)] for k,l in lamps.items()},
         scene=[settings(s),settings(photo)],bake=s['bake_dir'],
         cameras={c.name:camera(c) for c in bpy.data.objects if c.type=='CAMERA'},
         images=sorted(i.name for i in bpy.data.images if i.source=='FILE' and i.packed_file),
         count=len(bpy.data.objects))


def expose(doc,action):
    plan=read(doc)
    folder=doc.parent
    asset=folder/'digital_human_studio.blend'
    preset=folder/'receipt.json'
    if (plan['worker']!=digest(__file__) or plan['nodes']!=digest(diffuser_nodes.__file__)
          or plan['shot']!=digest(render.__file__) or plan['plates']!=digest(plates.__file__)):
        raise ValueError('Unknown rendering code')
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.view_layer.update()
    baseline=state(plan)
    if action=='save':
        if plan['source']!=digest(bpy.data.filepath) or baseline['images']!=sorted(plan['images']):
            raise ValueError('Unrecognised packed asset')
        for name,spec in plan['adjust'].items():
            diffuser_nodes.install(bpy.data.objects[name],spec)
        if plan['adjust']:
            bpy.context.scene['diffusers']='Editable falloff on two eye panels. Integrated power and second moment fixed.'
        if state(plan)!=baseline:
            raise ValueError('Unexpected scene change')
        scene.save(asset,pack=False)
        write(preset,dict(input=digest(doc),model=digest(asset),state=baseline))
        return
    receipt=read(preset)
    if (receipt['input']!=digest(doc) or receipt['model']!=digest(bpy.data.filepath)
          or receipt['state']!=baseline):
        raise ValueError('Reopened studio changed')
    for k,spec in plan['adjust'].items():
        a=bpy.data.objects[k].data
        if not a.use_nodes or a.get('apron_width')!=spec['margin'] or a.get('power_mix')!=spec['amount']:
            raise ValueError('Missing lamp graph')
    for key,bounds in plan['boxes'].items():
        target=folder/(key+'.png')
        log=target.with_suffix('.json')
        if log.is_file() and target.is_file():
            previous=read(log)
            if previous['model']==receipt['model'] and previous['sha']==digest(target):
                continue
        name=('bare_' if plan['bare'] else '')+key
        with render.shot(name,plan['film'][1],plan['samples']) as s:
            c=s.cycles
            r=s.render
            w,h=plan['film']
            if (r.resolution_x,r.resolution_y,r.resolution_percentage)!=(w,h,100):
                raise ValueError('Camera resolution changed')
            r.use_border=r.use_crop_to_border=True
            r.border_min_x,r.border_min_y=0.,0.
            x,y,r.border_max_x,r.border_max_y=plates.border(w,h,bounds)
            r.border_min_x,r.border_min_y=x,y
            c.use_adaptive_sampling=c.use_animated_seed=False
            c.seed=plan['seed']
            c.use_denoising=True
            c.denoiser='OPENIMAGEDENOISE'
            r.image_settings.color_depth='16'
            r.image_settings.color_mode='RGB'
            r.image_settings.file_format='PNG'
            bpy.context.view_layer.update()
            temp=folder/'hold.png'
            scene.render(temp)
            temp.replace(target)
            write(log,dict(sha=digest(target),model=receipt['model'],device=c.device,
                camera=s.camera.name,samples=c.samples,seed=c.seed,bounds=bounds,
                bare=bpy.data.collections[render.GLASSES].hide_render))


if __name__=='__main__':
    doc,action=sys.argv[sys.argv.index('--')+1:]
    expose(Path(doc),action)
