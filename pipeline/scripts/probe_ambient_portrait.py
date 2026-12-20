"""Make and verify a third independent lighting setup with the matched photographic lens."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import read,write,digest
from scripts import scene,studio,probe_incident_light
from scripts.render import still
from scripts.publish import TITLES


def state(s):
    layer=s.view_layers[0]
    return dict(name=s.name,world=s.world.name,version=s['version'],camera=s.camera.name,
         matrix=[list(row) for row in s.camera.matrix_world],focus=s.camera.data.dof.focus_distance,
         lens=s.camera.data.lens,transform=s.view_settings.view_transform,look=s.view_settings.look,
         exposure=s.view_settings.exposure,gamma=s.view_settings.gamma,
         lights=sorted(o.name for o in layer.objects if not o.hide_render and o.type=='LIGHT'),
         panels=sorted(o.name for o in layer.objects if not o.hide_render
            and o.name.startswith(('Optical slot • ','Window bank • '))),
         visible=sorted(o.name for o in layer.objects if not o.hide_render and o.type in ('MESH','CURVES')
            and not o.name.startswith(('Optical slot • ','Window bank • '))),
         resolution=[s.render.resolution_x,s.render.resolution_y])


def create(src,record):
    old=state(src)
    p=src.copy()
    p.name='03 • '+record['name']
    # A background session may keep zero scene users even after switching windows.
    p.use_fake_user=True
    bpy.context.window.scene=p
    config=record['settings']
    changed=record['light']
    if changed:
        p.world=src.world.copy()
        p.world.name='Window illumination • '+record['name']
        probe_incident_light.light(p.world,changed,True)
        p.world.node_tree.nodes['Incident panorama'].image.pack()
        layer=p.view_layers[0].layer_collection.children
        for key in [studio.REF,studio.LIGHTS]:
            layer[key].exclude=True
        p['Source of incident light']=changed['file']
        p['Model release']='Single HDR room. Camera backdrop retained. No other emitters in the active layer.'
    p.render.filepath='//matched.png'
    p.render.resolution_percentage=100
    p.render.resolution_y=config['size']
    p.render.resolution_x=round(config['size']*record['size'][0]/record['size'][1])
    p.render.use_border=False
    p.render.use_crop_to_border=False
    p.render.image_settings.color_mode='RGB'
    p.render.image_settings.color_depth='16'
    p.render.image_settings.file_format='PNG'
    p.cycles.use_adaptive_sampling=True
    p.cycles.adaptive_threshold=config['noise']
    p.cycles.adaptive_min_samples=min(12,config['spp'])
    p.cycles.samples=config['spp']
    p.cycles.seed=config['seed']
    p.cycles.use_animated_seed=False
    p.cycles.use_denoising=True
    p.cycles.denoiser='OPENIMAGEDENOISE'
    p.cycles.sample_clamp_direct=0.
    p.cycles.device='CPU'
    bpy.context.view_layer.update()
    now=state(p)
    if (any(now[k]!=old[k] for k in ('version','camera','matrix','focus','lens','transform','look',
                                  'gamma','exposure','visible'))
            or state(src)!=old or (changed and (now['lights'] or now['panels'])) or not old['lights']
            or any(i.source=='FILE' and not i.packed_file for i in bpy.data.images)):
        details=dict(view=[k for k in now if now[k]!=old[k]],source=[k for k in old if state(src)[k]!=old[k]],
             objects=sorted(set(now['visible'])^set(old['visible'])),before=old['lights'],after=now['lights'],
             files=[i.name for i in bpy.data.images if i.source=='FILE' and not i.packed_file])
        raise ValueError('Mismatched light probe '+str(details))
    return p


def expose(doc):
    root=doc.parent
    recipe=read(doc)
    if (digest(__file__)!=recipe['worker'] or digest(probe_incident_light.__file__)!=recipe['hardware']
             or digest(bpy.data.filepath)!=recipe['source']):
        raise ValueError('Input changed')
    original={k:state(bpy.data.scenes[k]) for k in TITLES}
    src=bpy.data.scenes[TITLES[1]]
    if any(state(src)[k]!=v for k,v in recipe['response'].items()):
        raise ValueError('Unregistered camera response '+str(state(src)['gamma']))
    p=create(src,recipe)
    bpy.context.preferences.filepaths.save_version=0
    model=root/'portrait.blend'
    scene.save(model,pack=False)
    pose=state(p)
    if any(state(bpy.data.scenes[k])!=original[k] for k in TITLES):
        raise ValueError('An original camera or lamp was modified')
    bpy.ops.wm.open_mainfile(filepath=str(model),load_ui=False,use_scripts=False)
    p=bpy.data.scenes[pose['name']]
    bpy.context.window.scene=p
    bpy.context.view_layer.update()
    if (not p.use_fake_user or state(p)!=pose
            or any(state(bpy.data.scenes[k])!=original[k] for k in TITLES)
            or any(i.source=='FILE' and not i.packed_file for i in bpy.data.images)):
        raise ValueError('Stored calibrated scene has changed')
    scene.device()
    still(p,root/'matched.png')
    write(root/'exposure.json',dict(state=pose,reopened=True,source=digest(doc),model=digest(model),
         image=digest(root/'matched.png'),meta=digest(root/'matched.json'),original=original))


if __name__=='__main__':
    expose(Path(sys.argv[sys.argv.index('--')+1]))
