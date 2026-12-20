"""Test the shape of an existing physical lamp in an isolated Cycles studio."""
from pathlib import Path
import sys
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import render
from scripts.common import read,write,digest

TARGET='01 • Portrait'
PHOTO='02 • Photo match'
LAMPS={'eyelight':'Eye • reflected strip','companion':'Eye • lower softbox'}


def close(a,b):
    return len(a)==len(b) and all(abs(x-y)<2.e-6 for x,y in zip(a,b))


def install(settings,which):
    s=bpy.context.scene
    obj=bpy.data.objects[LAMPS[which]]
    data=obj.data
    if (s.name!=TARGET or obj.name not in bpy.context.view_layer.objects or not obj.get('eye_panel') or
            any(obj.name in layer.objects for layer in bpy.data.scenes[PHOTO].view_layers) or data.type!='AREA' or data.users!=1 or
            abs(data.energy-settings['power'])>1.e-5 or not close(data.color,settings['color']) or
            not close(obj.location,settings['location']) or not .012<=min(settings['size'])<=.24 or
            not max(settings['size'])<=.33):
        raise ValueError('Source does not belong to this studio')
    shape=settings.get('shape','RECTANGLE')
    if shape not in ('ELLIPSE','RECTANGLE'):
        raise ValueError('A two-axis panel is required')
    data.shape=shape
    data.size,data.size_y=settings['size']
    bpy.context.view_layer.update()
    if not close([data.size,data.size_y],settings['size']) or data.shape!=shape:
        raise ValueError('Incorrect panel dimensions')


def survey(lab):
    plan=read(lab/'request.json')
    s=bpy.context.scene
    shot=plan['shot']
    if (plan['model']!=digest(bpy.data.filepath) or s.name!=TARGET or
            plan['worker']!=digest(Path(__file__)) or s.camera.name!='Portrait • front'):
        raise ValueError('Foreign eye test')
    data=bpy.data.objects[LAMPS[plan['which']]].data
    if (data.shape!=plan['basis'].get('shape','RECTANGLE')
        or not close((data.size,data.size_y),plan['basis']['size'])):
        raise ValueError('Wrong starting softbox')
    s.render.image_settings.color_depth='16'
    s.render.use_persistent_data=True
    s.render.use_border='crop' in shot
    s.render.use_crop_to_border=False
    if s.render.use_border:
        s.render.border_min_x,s.render.border_max_x,s.render.border_min_y,s.render.border_max_y=shot['crop']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_animated_seed=False
    s.cycles.seed=shot['seed']
    sha=digest(lab/'request.json')
    for i,trial in enumerate(plan['trials']):
        path=lab/f'{i:03d}.png'
        receipt=path.with_suffix('.receipt')
        if receipt.is_file():
            continue
        install(trial['light'],plan['which'])
        with render.shot(trial['view'],shot['edge'],shot['samples']) as current:
            render.still(current,path)
            write(receipt,dict(request=sha,trial=trial,index=i,image=digest(path),
                   camera=digest(path.with_suffix('.json')),seed=s.cycles.seed))
        print('Iris panel',i,trial['view'],data.shape,data.size,data.size_y,flush=True)


if __name__=='__main__':
    survey(Path(sys.argv[sys.argv.index('--')+1]).resolve())
