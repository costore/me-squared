"""Real parallel Cycles controls for a fixed studio back panel. Never move the face."""
import sys,bpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene,studio,render
from scripts.common import read,write,digest

NAME='Nape • bounce'
LOWER='Nape • lower fill'
TARGET='01 • Portrait'
PHOTO='02 • Photo match'


def install(settings):
    configure(NAME,settings)
    configure(LOWER,(settings or {}).get('nape'))


def configure(name,settings):
    obj=bpy.data.objects.get(name)
    if obj:
        data=obj.data
        bpy.data.objects.remove(obj,do_unlink=True)
        if not data.users:
            bpy.data.lights.remove(data)
    if settings is None:
        return
    if (bpy.context.scene.name!=TARGET or settings['position'][1]<.32 or
            not .01<=settings['watts']<=25. or min(settings['size'])<.12):
        raise ValueError('Unregistered rear source')
    lamp=scene.area(name,settings['position'],settings['focus'],settings['size'][0],
             settings['watts'],settings['color'],studio.LIGHTS)
    lamp.data.shape=settings.get('shape','RECTANGLE')
    lamp.data.size_y=settings['size'][1]
    if 'spread' in settings:
        if not .017<=settings['spread']<=3.141593:
            raise ValueError('Rear emitter spread outside optical range')
        lamp.data.spread=settings['spread']
    lamp.visible_transmission=False
    # Keep the photo unchanged by using the studio's existing isolated collection.
    bpy.context.view_layer.update()
    if name not in bpy.context.view_layer.objects or name in bpy.data.scenes[PHOTO].view_layers[0].objects:
        raise ValueError('Back panel leaked to the wrong scene')


def study(folder):
    plan=read(folder/'request.json')
    s=bpy.context.scene
    if (plan['model']!=digest(bpy.data.filepath) or s.name!=TARGET or
        s.camera.name!='Portrait • front' or NAME in bpy.data.objects or LOWER in bpy.data.objects):
        raise ValueError('Different source for the rear lighting exposures')
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    s.cycles.seed=plan['shot']['seed']
    s.render.image_settings.color_depth='16'
    s.render.use_persistent_data=True
    source=digest(folder/'request.json')
    for i,row in enumerate(plan['trials']):
        path=folder/f'{i:03d}.png'
        entry=path.with_suffix('.json')
        proof=path.with_suffix('.receipt')
        if proof.exists():
            continue
        install(row['lamp'])
        with render.shot(row['view'],plan['shot']['height'],plan['shot']['samples']) as live:
            render.still(live,path)
            write(proof,dict(request=source,image=digest(path),metadata=digest(entry),
                     index=i,trial=row,seed=s.cycles.seed,isolated=all(k not in bpy.data.scenes[PHOTO].view_layers[0].objects for k in (NAME,LOWER))))
        print('Back panel',i,row['view'],row['lamp'],flush=True)


if __name__=='__main__':
    study(Path(sys.argv[sys.argv.index('--')+1]).resolve())
