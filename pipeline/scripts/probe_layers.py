"""Read additive light group EXRs. This compositor exists only in a discarded probe."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import read,write,digest


def capture(lab):
    doc=lab/'spec.json'
    req=read(doc)
    s=bpy.context.scene
    if req['source']!=digest(bpy.data.filepath):
        raise ValueError('Unknown light calibration')
    opt=req['settings']
    dev=scene.device()
    v=s.view_layers[0]
    if len(v.lightgroups) or s.use_nodes:
        raise ValueError('Expected a clean reference scene')
    for name,label in req['sources'].items():
        v.lightgroups.add(name=name)
        if label=='WORLD':
            s.world.lightgroup=name
        elif label is not None:
            lamp=bpy.data.objects[label]
            if lamp.type!='LIGHT' or lamp.hide_render:
                raise ValueError('Missing calibration lamp')
            lamp.lightgroup=name
    for obj in s.objects:
        if not obj.lightgroup and obj.type in {'MESH','CURVE','CURVES','LIGHT'}:
            obj.lightgroup='Fixed'
    s.cycles.samples=opt['samples']
    s.cycles.seed=opt['seed']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_animated_seed=False
    s.cycles.use_denoising=False
    v.cycles.use_denoising=False
    s.render.resolution_percentage=opt['percent']
    v.update_render_passes()
    v.update()
    s.use_nodes=True
    s.render.use_compositing=True
    t=s.node_tree
    t.nodes.clear()
    image=t.nodes.new('CompositorNodeRLayers')
    out=t.nodes.new('CompositorNodeOutputFile')
    out.base_path=str(lab)
    out.format.file_format='OPEN_EXR'
    out.format.color_depth='16'
    out.format.color_mode='RGB'
    out.format.exr_codec='ZIP'
    out.file_slots.clear()
    channels=['Combined',*req['sources']]
    for layer in channels:
        key='Image' if layer=='Combined' else 'Combined_'+layer
        t.links.new(image.outputs[key],out.file_slots.new(layer+'_'))
    bpy.ops.render.render()
    images={}
    for layer in channels:
        path=lab/(layer+'.exr')
        (lab/(layer+'_%04d.exr'%s.frame_current)).replace(path)
        images[layer]=digest(path)
    write(lab/'groups.json',dict(spec=digest(doc),device=dev,channels=images,
           lens=s.camera.data.lens,matrix=[list(row) for row in s.camera.matrix_world]))


if __name__=='__main__':
    capture(Path(sys.argv[sys.argv.index('--')+1]).resolve())
