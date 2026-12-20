"""Diagnostic exposure of one immutable calibrated camera, written in scene-linear EXR."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import read,write,digest
from scripts import plates,scene,render,probe_ambient_portrait
from scripts.build_skin_material import MAIN


def capture(doc):
    plan=read(doc)
    folder=doc.parent
    scene_name=plan['pose']['name']
    if (plan['model']!=digest(bpy.data.filepath) or plan['worker']!=digest(__file__)
            or plan['visibility']!=digest(probe_ambient_portrait.__file__)):
        raise ValueError('Probe or model changed')
    s=bpy.data.scenes[scene_name]
    bpy.context.window.scene=s
    bpy.context.view_layer.update()
    if probe_ambient_portrait.state(s)!=plan['pose'] or s.use_nodes:
        raise ValueError('Different lighting or pose')
    head=bpy.data.objects[MAIN]
    if not plan['pigment']:
        # Isolate albedo without changing specularity, micro-relief or subsurface controls.
        mat=head.data.materials[0].copy()
        head.data.materials[0]=mat
        skin=mat.node_tree.nodes['Skin']
        socket=skin.inputs['Base Color']
        if not socket.is_linked:
            raise ValueError('Expected a fitted pigment connection')
        mat.node_tree.links.remove(socket.links[0])
        socket.default_value=(*plan['color'],1.)
    s.view_layers[0].layer_collection.children[render.GLASSES].exclude=not plan['frame']
    bpy.context.view_layer.update()
    if plan['frame']!=('Lens.R' in s.view_layers[0].objects):
        raise ValueError('Incorrect frame state')
    opt=plan['settings']
    r=s.render
    c=s.cycles
    c.use_adaptive_sampling=c.use_animated_seed=False
    c.samples=opt['spp']
    c.seed=opt['seed']
    c.device='CPU'
    w,h=r.resolution_x,r.resolution_y
    if [w,h]!=[1280,1707] or r.resolution_percentage!=100:
        raise ValueError('Unregistered calibration')
    r.use_border=r.use_crop_to_border=True
    a,b,r.border_max_x,r.border_max_y=plates.border(w,h,opt['bounds'])
    r.border_min_x,r.border_min_y=a,b
    r.image_settings.file_format='OPEN_EXR'
    r.image_settings.color_mode='RGB'
    r.image_settings.color_depth='32'
    r.filepath='//scene.exr'
    s['Calibration only']=plan['label']
    bpy.context.preferences.filepaths.save_version=0
    scene.save(folder/'separation.blend',pack=False)
    scene.render(folder/'scene.exr')
    r.image_settings.file_format='PNG'
    r.image_settings.color_depth='16'
    bpy.data.images['Render Result'].save_render(str(folder/'proof.png'),scene=s)
    write(folder/'result.json',dict(spec=digest(doc),seed=c.seed,spp=c.samples,
          files={name:digest(folder/name) for name in ['proof.png','scene.exr','separation.blend']}))


if __name__=='__main__':
    capture(Path(sys.argv[sys.argv.index('--')+1]))
