"""One unmodified HDR map drives all non-camera interactions in a separate scene."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from mathutils import Vector
from scripts.common import MODELS,read,write,digest
from scripts import scene


def light(world,recipe,sweep=False):
    tree=world.node_tree
    nodes=tree.nodes
    source=MODELS/'lighting'/recipe['file']
    if digest(source)!=recipe['sha256']:
        raise ValueError('Uncalibrated environment')
    if sweep:
        output=next(k for k in nodes if k.type=='OUTPUT_WORLD' and k.is_active_output)
        display=output.inputs['Surface'].links[0].from_node
        if display.type!='MIX_SHADER' or display.inputs[2].links[0].from_node.name!='Backdrop':
            raise ValueError('Unable to isolate the plate behind the sitter')
        attach=display.inputs[1]
    else:
        nodes.clear()
        output=nodes.new('ShaderNodeOutputWorld')
        output.location=(650,180)
        attach=output.inputs['Surface']
    def node(kind,label,x):
        item=nodes.new('ShaderNode'+kind)
        item.label=item.name=label
        item.location=(x,1980 if sweep else 180)
        return item
    origin=node('TexCoord','Incident world direction',-1510)
    orientation=node('Mapping','Measured orientation',-1300)
    orientation.vector_type='VECTOR'
    orientation.inputs['Rotation'].default_value[2]=recipe['yaw']
    image=node('TexEnvironment','Incident panorama',-1015)
    image.image=bpy.data.images.load(str(source),check_existing=False)
    image.image.colorspace_settings.name='Non-Color'
    image.interpolation='Linear'
    tint=node('VectorMath','Room white balance',-620)
    tint.operation='MULTIPLY'
    tint.inputs[1].default_value=recipe['tint']
    out=node('Background','Incident radiance',-342)
    out.inputs['Strength'].default_value=recipe['gain']
    for a,b in [(origin.outputs['Generated'],orientation.inputs['Vector']),
                (orientation.outputs[0],image.inputs['Vector']),(image.outputs['Color'],tint.inputs[0]),
                (tint.outputs[0],out.inputs['Color']),(out.outputs[0],attach)]:
        tree.links.new(a,b)
    # Remove the old unconnected lighting network from the new world only.
    def ancestors(obj,keep):
        if obj.name not in keep:
            keep.add(obj.name)
            for socket in obj.inputs:
                for link in socket.links:
                    ancestors(link.from_node,keep)
    keep=set()
    ancestors(output,keep)
    for k in list(nodes):
        if k.name not in keep:
            nodes.remove(k)
    world.cycles.sampling_method='MANUAL'
    world.cycles.sample_map_resolution=1024
    world['reflection_source']=recipe['file']
    world['description']='One CC0 panorama for all illumination and reflections. No artificial area lights.'


def reference(doc):
    plan=read(doc)
    root=doc.parent
    opts=plan['card']
    if plan['worker']!=digest(__file__):
        raise ValueError('Unregistered probe')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    s.render.engine='CYCLES'
    c=s.cycles
    c.device='CPU'
    c.seed=opts['seed']
    c.samples=opts['spp']
    c.use_denoising=False
    c.use_adaptive_sampling=False
    c.sample_clamp_indirect=0.
    c.sample_clamp_direct=0.
    r=s.render
    r.resolution_x=r.resolution_y=opts['size']
    r.resolution_percentage=100
    r.image_settings.file_format='OPEN_EXR'
    r.image_settings.color_depth='32'
    r.image_settings.color_mode='RGB'
    w=s.world=bpy.data.worlds.new('Radiometry')
    w.use_nodes=True
    light(w,plan['light'])
    cam=bpy.data.cameras.new('Radiometer')
    s.camera=bpy.data.objects.new(cam.name,cam)
    s.collection.objects.link(s.camera)
    cam.type='ORTHO'
    cam.ortho_scale=.1
    mesh=bpy.data.meshes.new('Diffuse card')
    mesh.from_pydata([(-.15,-.15,0.),(.15,-.15,0.),(.15,.15,0.),(-.15,.15,0.)],[],[(0,1,2,3)])
    card=bpy.data.objects.new(mesh.name,mesh)
    s.collection.objects.link(card)
    m=bpy.data.materials.new('Lambertian control')
    m.use_nodes=True
    m.node_tree.nodes.clear()
    f=m.node_tree.nodes.new('ShaderNodeBsdfDiffuse')
    f.inputs['Color'].default_value=(*([opts['albedo']]*3),1.)
    out=m.node_tree.nodes.new('ShaderNodeOutputMaterial')
    m.node_tree.links.new(f.outputs[0],out.inputs[0])
    card.data.materials.append(m)
    r.use_persistent_data=True
    files={}
    for i,normal in enumerate(opts['normals']):
        n=Vector(normal).normalized()
        card.rotation_euler=n.to_track_quat('Z','Y').to_euler()
        s.camera.location=n*.54
        s.camera.rotation_euler=(-n).to_track_quat('-Z','Y').to_euler()
        bpy.context.view_layer.update()
        file=root/f'card-{i}.exr'
        scene.render(file)
        files[file.name]=digest(file)
    write(root/'measured.json',dict(source=digest(doc),files=files))


if __name__=='__main__':
    reference(Path(sys.argv[sys.argv.index('--')+1]))
