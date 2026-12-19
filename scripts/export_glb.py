"""Derive a portable glTF model from the final packed Blender portrait, in memory only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import bpy
from scripts import scene
from scripts.common import OUT,CONFIG,ROOT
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
    steps=min(n//count,config)
    ix=np.rint(np.linspace(0,n//count-1,steps)).astype(int)
    pos=positions.reshape(count,-1,3)[:,ix]
    thick=radii.reshape(count,-1)[:,ix]
    vertices,faces=tubes(pos,thick*CONFIG['glb']['radius_factor'],CONFIG['glb']['profile_sides'])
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
    m.materials.append(material)
    o['strands']=count
    bpy.data.objects.remove(obj,do_unlink=True)
    return o


def main(path):
    path=path.resolve()
    path.parent.mkdir(parents=True,exist_ok=True)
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
    print(path,path.stat().st_size,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[sys.argv.index('--')+1]) if '--' in sys.argv else OUT/'digital_human.glb')
