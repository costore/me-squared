"""Keep the master head and matched scene. Save an independently metered macro setup."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene,render,studio,probe_iris_flash as bench
from scripts.common import read,write,digest
from scripts.publish import TITLES


def pose(s):
    cam=s.camera
    ref=bpy.data.scenes[TITLES[1]]
    current=s.view_layers[0]
    other=ref.view_layers[0]
    if (s.name!=TITLES[0] or cam.name!='Portrait • eye' or s.use_nodes
       or render.GLASSES not in current.layer_collection.children
       or 'Lens.R' in current.objects or 'Lens.R' not in other.objects
       or not other.layer_collection.children[studio.LIGHTS].exclude
       or bpy.data.collections[render.GLASSES].hide_render):
        raise ValueError('Active lamps or lens changed')
    def lamps(layer):
        return {o.name:dict(energy=o.data.energy,color=list(o.data.color),shape=o.data.shape,
                   orientation=list(map(list,o.matrix_world))) for o in layer.objects if o.type=='LIGHT' and not o.hide_render}
    return dict(eye=cam.name,position_m=list(cam.location),camera_matrix=list(map(list,cam.matrix_world)),
            version=s['version'],lens_mm=cam.data.lens,focus_m=cam.data.dof.focus_distance,
            fstop=cam.data.dof.aperture_fstop,dof=cam.data.dof.use_dof,
            look=s.view_settings.look,film=s.view_settings.view_transform,exposure=s.view_settings.exposure,
            gamma=s.view_settings.gamma,lamps=lamps(current),matched=lamps(other),
            matched_camera=list(map(list,ref.camera.matrix_world)),world=s.world.name,
            images=sorted(i.name for i in bpy.data.images if i.source=='FILE' and i.packed_file))


def make(doc):
    spec=read(doc)
    root=doc.parent
    base=spec['bank']
    if spec['worker']!=digest(__file__) or base['capture']!=digest(bench.__file__):
        raise ValueError('Worker changed')
    active=bench.start(base)
    bpy.context.preferences.filepaths.save_version=0
    for k,p in spec['levels'].items():
        if k in active:
            lamp=active[k]
            if lamp.data.users!=1 or not 0.<=p<=2.:
                raise ValueError('Unexpected lamp')
            lamp.data.energy*=p
        else:
            bench.add(base,k,p)
    with render.shot('eye',4096,spec['spp']) as s:
        bpy.data.collections[render.GLASSES].hide_render=False
        s.view_layers[0].layer_collection.children[render.GLASSES].exclude=True
        s.render.filepath='//renders/eye.png'
        s.render.image_settings.color_depth='16'
        s['photographic_use']='Bare right eye, macro flash study. The matched scene retains its spectacles.'
        bpy.context.view_layer.update()
        original=pose(s)
        model=root/'digital_human_eye.blend'
        scene.save(model,pack=False)
    bpy.ops.wm.open_mainfile(filepath=str(model),load_ui=False,use_scripts=False)
    s=bpy.context.scene
    bpy.context.view_layer.update()
    if original!=pose(s):
        raise ValueError('Cannot reproduce macro camera and light')
    write(root/'model.json',dict(input=digest(doc),model=digest(model),pose=original))


def shoot(doc):
    plan=read(doc)
    s=bpy.context.scene
    root=doc.parent
    if (digest(bpy.data.filepath)!=plan['source'] or digest(__file__)!=plan['worker']
               or pose(s)!=plan['pose']):
        raise ValueError('Wrong lamp state or camera')
    settings=plan['capture']
    r=s.render
    r.resolution_x=settings['width']
    r.resolution_y=round(settings['width']*.65)
    if r.resolution_percentage!=100:
        raise ValueError('Unsupported frame')
    bench.border(s,settings['crop'])
    c=s.cycles
    c.use_adaptive_sampling=c.use_animated_seed=False
    c.seed=settings['seed']
    c.samples=settings['samples']
    c.use_denoising=True
    c.denoiser='OPENIMAGEDENOISE'
    device=scene.device()
    temp=root/'partial.png'
    scene.render(temp)
    result=root/'eye.png'
    temp.replace(result)
    write(root/'log.json',dict(receipt=digest(doc),image=digest(result),size=[r.resolution_x,r.resolution_y],
                              samples=c.samples,seed=c.seed,device=device))


if __name__=='__main__':
    action,doc=sys.argv[sys.argv.index('--')+1:]
    (make if action=='prepare' else shoot)(Path(doc))
