"""Through-lens skin-footprint measurements in a disposable Blender process.

Replace only the surface output on the head. Leave true displacement,
subdivision, strand widths, camera and refractive lens interfaces intact.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.build_skin_material import MAIN
from scripts.common import read,write,digest


def emitter(mat):
    nodes=mat.node_tree.nodes
    link=mat.node_tree.links.new
    output=next(n for n in nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output)
    src=nodes.new('ShaderNodeEmission')
    src.inputs[0].default_value=(0.,0.,0.,1.)
    link(src.outputs[0],output.inputs['Surface'])
    if output.inputs['Volume'].is_linked:
        mat.node_tree.links.remove(output.inputs['Volume'].links[0])
    return src.inputs['Color']


def matte(mat):
    if mat is not None and mat.use_nodes and any(n.type=='OUTPUT_MATERIAL' for n in mat.node_tree.nodes):
        emitter(mat)


def lens(mat):
    tree=mat.node_tree
    output=next(n for n in tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output)
    trans=next(n for n in tree.nodes if n.bl_idname=='ShaderNodeBsdfRefraction')
    trans.inputs['Color'].default_value=(1.,1.,1.,1.)
    tree.links.new(trans.outputs[0],output.inputs['Surface'])


def head(mat):
    tree=mat.node_tree
    n=tree.nodes
    connect=tree.links.new
    terminal=emitter(mat)
    vector=n.new('ShaderNodeVectorMath')
    vector.operation='ADD'
    vector.inputs[1].default_value=(0.,0.,1.)
    connect(n['Portrait UV'].outputs['UV'],vector.inputs[0])
    color=n['Skin'].inputs['Base Color'].links[0].from_socket
    def output(key):
        connect(color if key=='control' else vector.outputs[0],terminal)
    return output


def measure(path):
    request=read(path/'source.json')
    stamp=digest(path/'source.json')
    if request['sha']!=digest(bpy.data.filepath):
        raise ValueError('Mismatched atlas source mesh')
    opt=request['options']
    s=bpy.context.scene
    dev=scene.device()
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=False
    s.cycles.samples=opt['samples']
    s.cycles.seed=opt['seed']
    s.cycles.blur_glossy=0.
    s.render.resolution_percentage=opt['percent']
    s.render.use_compositing=False
    s.render.use_sequencer=False
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.color_depth='32'
    s.render.image_settings.exr_codec='ZIP'
    s.render.use_persistent_data=True
    s.world=bpy.data.worlds.new('Unlit registration')
    s.world.color=(0.,0.,0.)
    s.world.use_nodes=True
    s.world.node_tree.nodes['Background'].inputs['Strength'].default_value=0.
    hairs=[]
    mat=bpy.data.objects[MAIN].data.materials[0]
    seen=set()
    for ob in s.objects:
        if ob.type=='LIGHT':
            ob.hide_render=True
        if ob.type=='CURVES' and not ob.hide_render:
            hairs.append(ob)
        for slot in ob.material_slots:
            m=slot.material
            if not m or m==mat or m in seen:
                continue
            seen.add(m)
            if ob.name.startswith('Lens.'):
                lens(m)
            else:
                matte(m)
    paint=head(mat)
    hashes={}
    for key in ['visible','bare','control']:
        for item in hairs:
            item.hide_render=key!='visible'
        paint(key)
        file=path/(key+'.exr')
        desc=file.with_suffix('.json')
        if not (file.exists() and desc.exists() and read(desc)['sha']==digest(file)
                and read(desc)['source']==stamp):
            tmp=file.with_suffix('.partial.exr')
            scene.render(tmp)
            tmp.replace(file)
            write(desc,dict(sha=digest(file),device=dev,source=stamp))
        hashes[key]=digest(file)
    write(path/'valid.json',dict(files=hashes,source=stamp))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
