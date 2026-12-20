"""Reopen the original cropped camera. Split this one exposure into additive Cycles groups."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import read,write,digest


def measure(doc):
    plan=read(doc)
    directory=doc.parent
    if digest(bpy.data.filepath)!=plan['blend'] or digest(__file__)!=plan['worker']:
        raise ValueError('Different starting exposure')
    s=bpy.context.scene
    r=s.render
    c=s.cycles
    layer=s.view_layers[0]
    if s.use_nodes or len(layer.lightgroups) or not (r.use_crop_to_border and r.use_border):
        raise ValueError('Expected a pristine recorded eye closeup')
    if s.name!='01 • Portrait' or c.seed!=plan['seed'] or c.samples!=plan['spp']:
        raise ValueError('Incompatible portrait')
    emitters=plan['sources']
    state={}
    for k in emitters:
        layer.lightgroups.add(name=k)
    for o in s.objects:
        group='Residual'
        if o.type=='LIGHT' and (k:=o.name.removeprefix('Portrait • ')) in plan['lights'] and not o.hide_render:
            group=k
            state[k]=dict(glossy=o.visible_glossy,transmission=o.visible_transmission,
                diffuse=o.visible_diffuse,power=o.data.energy)
        if o.name.startswith('Surround • '):
            group='Sweep'
        o.lightgroup=group
    if set(plan['lights'])!=set(state):
        raise ValueError('Light assignment mismatch')
    s.world.lightgroup='Room'
    layer.update_render_passes()
    layer.update()
    s.use_nodes=True
    r.use_compositing=True
    c.use_denoising=False
    tree=s.node_tree
    tree.nodes.clear()
    passes=tree.nodes.new('CompositorNodeRLayers')
    tree.links.new(passes.outputs['Image'],tree.nodes.new('CompositorNodeComposite').inputs['Image'])
    for k in ['Total']+emitters:
        out=tree.nodes.new('CompositorNodeOutputFile')
        out.base_path=str(directory)
        out.format.file_format='OPEN_EXR'
        out.format.color_depth='32'
        out.format.color_mode='RGB'
        out.file_slots[0].path=k+'_'
        tree.links.new(passes.outputs['Image' if k=='Total' else 'Combined_'+k],out.inputs[0])
    device=scene.device()
    s.frame_set(1)
    bpy.context.preferences.filepaths.save_version=0
    scene.save(directory/'breakdown.blend',pack=False)
    bpy.ops.render.render()
    files={k:digest(directory/(k+'_0001.exr')) for k in ['Total']+emitters}
    write(directory/'record.json',dict(plan=digest(doc),engine=device,lamps=state,files=files,
                                          model=digest(directory/'breakdown.blend')))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
