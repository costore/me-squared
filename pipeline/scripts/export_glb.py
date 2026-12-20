"""Derive a portable glTF model from the final packed Blender portrait, in memory only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import bpy
from scripts import scene
from scripts.common import OUT,CONFIG,ROOT,write,digest
from scripts import portable_optics as response
from scripts.build_skin_material import MAIN
from scripts.fibres import tubes


def connect(m,texture,socket,bump=False):
    n=m.node_tree.nodes
    p=n.get('Principled BSDF')
    sample=n.new('ShaderNodeTexImage')
    sample.image=texture
    sample.location=(-660,200 if socket=='Base Color' else -125)
    link=m.node_tree.links.new
    value=sample.outputs['Color']
    if bump:
        normal=n.new('ShaderNodeNormalMap')
        normal.location=(-310,-420)
        sample.location=(-660,-400)
        normal.inputs['Strength'].default_value=.74
        link(value,normal.inputs['Color'])
        value=normal.outputs['Normal']
    link(value,p.inputs[socket])


def skin_material(head):
    src=head.data.materials[0].node_tree.nodes
    mat=scene.simple('Skin • glTF',(.37,.21,.13),.55,.27)
    connect(mat,src['base_color'].image,'Base Color')
    connect(mat,src['roughness'].image,'Roughness')
    connect(mat,src['normal'].image,'Normal',True)
    # Freeze the exact expression of the selected capture. Do not export
    # an inactive neutral basis in place of the observed subject.
    posed=head.data.shape_keys.key_blocks['Photo expression']
    p=np.empty(len(posed.data)*3,'f')
    posed.data.foreach_get('co',p)
    head.shape_key_clear()
    head.modifiers.clear()
    head.data.vertices.foreach_set('co',p)
    head.data.materials[0]=mat
    head.data.update()


def thin_sheet(name,alpha):
    m=scene.simple(name,(.73,.86,.945),.103,.66)
    m.surface_render_method='BLENDED'
    m.use_backface_culling=True
    m.node_tree.nodes['Principled BSDF'].inputs['Alpha'].default_value=alpha
    return m


def optical_layers():
    # Many general-purpose viewers do not trace nested refractive shells.
    # The portable version therefore uses alpha coatings and a glossy iris.
    cornea=thin_sheet('Corneal wet layer',.048)
    lens=thin_sheet('Optical coating',.024)
    tear=thin_sheet('Tear line',.136)
    for obj in bpy.context.scene.objects:
        if obj.type!='MESH':
            continue
        obj.display_type='TEXTURED'
        if obj.name.startswith('Cornea.'):
            obj.data.materials[0]=cornea
        elif obj.name.startswith('Lens.'):
            obj.data.materials[0]=lens
        elif obj.name.startswith('Tear line.'):
            obj.data.materials[0]=tear
        elif obj.name.startswith(('Iris.','Sclera.')):
            src=obj.data.materials[0].node_tree.nodes
            eye=obj.name.startswith('Iris.')
            m=scene.simple(obj.name+' • glTF',(.31,.28,.249),.26 if eye else .29,.28)
            tex=next(node.image for node in src if node.type=='TEX_IMAGE')
            connect(m,tex,'Base Color')
            _,rgba,_=response.sector(obj)
            if rgba is not None:
                colors=obj.data.color_attributes.new(name='Medial sclera',type='FLOAT_COLOR',domain='POINT')
                colors.data.foreach_set('color',rgba.ravel())
                graph=m.node_tree
                pin=graph.nodes['Principled BSDF'].inputs['Base Color']
                previous=pin.links[0].from_socket
                layer=graph.nodes.new('ShaderNodeVertexColor')
                layer.layer_name=colors.name
                product=graph.nodes.new('ShaderNodeMixRGB')
                product.blend_type='MULTIPLY'
                product.inputs[0].default_value=1.
                graph.links.new(previous,product.inputs[1])
                graph.links.new(layer.outputs['Color'],product.inputs[2])
                graph.links.new(product.outputs['Color'],pin)
                obj.data.update()
            obj.data.materials[0]=m


def strands(obj):
    attrs=obj.data.attributes
    count=len(obj.data.curves)
    n=len(attrs['position'].data)
    positions=np.empty(n*3,'f')
    radii=np.empty(n,'f')
    attrs['position'].data.foreach_get('vector',positions)
    attrs['radius'].data.foreach_get('value',radii)
    key=obj['region']
    config=CONFIG['glb']['samples'][key]
    ix,width,sides=response.sampling(key,n//count,config,CONFIG['glb']['profile_sides'],
                                     CONFIG['glb']['radius_factor'])
    pos=positions.reshape(count,-1,3)[:,ix]
    thick=radii.reshape(count,-1)[:,ix]
    vertices,faces=tubes(pos,thick*width,sides)
    col=obj.data.materials[0].diffuse_color[:3]
    material=scene.simple(key+' • portable',col,.62,.21)
    m=bpy.data.meshes.new('Fibres • '+key)
    o=scene.link(m.name,m,'04 • Groom')
    m.vertices.add(len(vertices))
    m.vertices.foreach_set('co',vertices.ravel())
    m.loops.add(faces.size)
    m.loops.foreach_set('vertex_index',faces.ravel())
    m.polygons.add(len(faces))
    m.polygons.foreach_set('loop_start',np.arange(0,faces.size,4,dtype=np.int32))
    m.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
    m.update(calc_edges=True)
    field=attrs.get('Filament pigment')
    if field is not None:
        if field.domain!='CURVE' or len(field.data)!=count:
            raise ValueError('Mismatched per-strand pigments')
        dye=np.empty(count,'f')
        field.data.foreach_get('value',dye)
        native=obj.data.materials[0].node_tree.nodes['Filament reflectance']
        rgba=response.filament(key,dye,col,native.inputs[2].default_value[:3])
        values=np.repeat(rgba,len(ix)*sides,axis=0)
        attr=m.color_attributes.new(name='Filament colour',type='FLOAT_COLOR',domain='POINT')
        attr.data.foreach_set('color',values.ravel())
        graph=material.node_tree
        attr_node=graph.nodes.new('ShaderNodeVertexColor')
        attr_node.layer_name=attr.name
        attr_node.location=(-420,80)
        graph.links.new(attr_node.outputs['Color'],graph.nodes['Principled BSDF'].inputs['Base Color'])
        o['pigment_count']=count
    m.materials.append(material)
    o['strands']=count
    bpy.data.objects.remove(obj,do_unlink=True)
    return o


def freeze_photo(head):
    """Detach zero-weight rest offsets before clearing their shape-key target.

    The native reference vertices already encode the measured pose. Removing
    their driver target first makes the rest transform jump to full strength.
    Work only on the in-memory export copy and retain the subdivision stack.
    """
    if head.data.shape_keys.key_blocks['Photo expression'].value!=1.:
        raise ValueError('Only the registered static photo can be exported')
    name='Static face • attachments'
    bound=[]
    for obj in bpy.context.scene.objects:
        mod=obj.modifiers.get(name)
        if mod is None:
            continue
        if (mod.type!='NODES' or mod.node_group.name!=name or obj.modifiers[0]!=mod
               or 'Rest position offset' not in obj.data.attributes):
            raise ValueError('Unexpected rest binding '+obj.name)
        obj.modifiers.remove(mod)
        bound.append(obj.name)
    if bound or head.get('reference_pose'):
        required={s+k for s in ('Tear line.','Tear line.film.','Medial canthus.') for k in 'RL'}
        required.update(o.name for o in bpy.context.scene.objects if o.type=='CURVES')
        if set(bound)!=required:
            raise ValueError('Missing or unexpected registered attachments')
        graph=bpy.data.node_groups[name]
        if not graph.users:
            bpy.data.node_groups.remove(graph)
        bpy.context.view_layer.update()
        print('Froze registered geometry',sorted(bound),flush=True)


def main(path,raw=False):
    path=path.resolve()
    tissue=response.from_scene(bpy.context.scene)
    path.parent.mkdir(parents=True,exist_ok=True)
    freeze_photo(bpy.data.objects[MAIN])
    skin_material(bpy.data.objects[MAIN])
    optical_layers()
    for obj in list(bpy.data.collections['04 • Groom'].objects):
        if obj.type=='CURVES':
            strands(obj)
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action='DESELECT')
    for obj in bpy.context.scene.objects:
        if obj.get('lighting_only'):
            continue
        if obj.type=='MESH' and obj.name!=MAIN and not obj.name.startswith(('Iris.','Sclera.')):
            while obj.data.uv_layers:
                obj.data.uv_layers.remove(obj.data.uv_layers[0])
        if obj.type in ('MESH','EMPTY'):
            obj.select_set(True)
    # Include the upstream copyright with the model.
    notice=bpy.data.texts['Credits.txt'].as_string()
    result=bpy.ops.export_scene.gltf(filepath=str(path),export_format='GLB',export_copyright=notice,
        use_selection=True,use_active_scene=True,export_animations=False,export_skins=False,
        export_morph=False,export_apply=True,export_cameras=False,export_lights=False,
        export_materials='EXPORT',export_image_format='AUTO',export_extras=True,
        export_texcoords=True,export_normals=True,export_tangents=True,export_yup=True,check_existing=False)
    if 'FINISHED' not in result or not path.is_file():
        raise RuntimeError('glTF export failed')
    if raw:
        write(path.with_suffix('.json'),dict(model=digest(bpy.data.filepath),sha=digest(path),tissue=tissue))
    else:
        response.finish(path,path,tissue,response.current())
    print(path,path.stat().st_size,flush=True)


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    main(Path(args[0]) if args else OUT/'digital_human.glb',raw='--raw-portfolio' in args)
