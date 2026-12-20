"""Separate all illuminating paths over the left spectacle lens of the public portrait."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import plates,scene,studio,probe_studio_energy,diffuser_nodes
from scripts.common import read,digest,write
from scripts.render import GLASSES


def render(doc):
    plan=read(doc)
    if (plan['blend']!=digest(bpy.data.filepath) or plan['capture']!=digest(__file__)
        or plan['worker']!=digest(probe_studio_energy.__file__) or plan['nodes']!=digest(diffuser_nodes.__file__)):
        raise ValueError('Unknown camera or lighting')
    s=bpy.context.scene
    layer=s.view_layers[0]
    active={o.name:o for o in layer.objects if o.type=='LIGHT' and not o.hide_render}
    if (s.name!='01 • Portrait' or s.camera.name!='Portrait • front' or set(active)!=set(plan['aliases'].values())
            or s.use_nodes or bpy.data.collections[GLASSES].hide_render):
        raise ValueError('Unverified lamp set '+str(sorted(active)))
    c=s.cycles
    r=s.render
    w,h=plan['film']
    r.resolution_x,r.resolution_y,r.resolution_percentage=w,h,100
    r.use_border=r.use_crop_to_border=True
    r.border_min_x,r.border_min_y,r.border_max_x,r.border_max_y=plates.border(w,h,plan['bounds'])
    c.samples=plan['spp']
    c.seed=plan['seed']
    c.use_adaptive_sampling=c.use_animated_seed=False
    c.use_denoising=True
    c.denoiser='OPENIMAGEDENOISE'
    r.image_settings.color_depth='16'
    r.image_settings.color_mode='RGB'
    r.filepath='//portrait.png'
    bpy.context.view_layer.update()
    if plan['mode']=='passes':
        # Blender strips dotted number suffixes from pass names. Rename lights
        # only in this disposable diagnostic copy and retain the original names.
        for key,name in plan['aliases'].items():
            active[name].name=key
        bpy.context.view_layer.update()
        probe_studio_energy.measure(doc)
        return
    if plan['mode']=='bare':
        layer.layer_collection.children[GLASSES].exclude=True
    for name,spec in plan['adjust'].items():
        lamp=active[name]
        if not lamp.visible_glossy:
            raise ValueError('Expected visible lamp')
        if spec.get('disable'):
            lamp.visible_glossy=False
            s['Study only']='Lamp glossy visibility blocked to isolate reflection.'
        else:
            diffuser_nodes.install(lamp,spec)
    bpy.context.view_layer.update()
    device=scene.device()
    root=doc.parent
    bpy.context.preferences.filepaths.save_version=0
    scene.save(root/'portrait.blend',pack=False)
    dest=root/'portrait.png'
    scene.render(root/'partial.png')
    (root/'partial.png').replace(dest)
    write(root/'record.json',dict(plan=digest(doc),engine=device,model=digest(root/'portrait.blend'),
        image=digest(dest),camera=list(map(list,s.camera.matrix_world)),lens=s.camera.data.lens,
        focus=s.camera.data.dof.focus_distance,exposure=s.view_settings.exposure,
        power={k:l.data.energy for k,l in active.items()}))


if __name__=='__main__':
    render(Path(sys.argv[sys.argv.index('--')+1]))
