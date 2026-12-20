"""Late material adjustments applied after the calibrated camera and the physical groom."""
import bpy
import numpy as np
from .common import CP,digest


def shaft(style):
    """Interpolate measured shaft pigmentation in object data. The scene is self-contained."""
    weights=CP/style['path']
    if digest(weights)!=style['sha']:
        raise ValueError('Unexpected pigmentation field')
    levels=np.load(weights)
    curves=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='beard')
    if len(curves.data.curves)!=len(levels) or not np.isfinite(levels).all() or levels.max()>1.00001:
        raise ValueError('Beard pigment differs from the fitted strand count or range')
    name='Pale whiskers'
    a=curves.data.attributes.new(name,'FLOAT','CURVE')
    a.data.foreach_set('value',np.ascontiguousarray(levels,dtype='f'))
    m=curves.data.materials[0]
    nodes=m.node_tree.nodes
    links=m.node_tree.links
    shader=next(n for n in nodes if n.bl_idname=='ShaderNodeBsdfHairPrincipled')
    shader.inputs['Roughness'].default_value=style['roughness']
    shader.inputs['Random Roughness'].default_value=style['random_roughness']
    attr=nodes.new('ShaderNodeAttribute')
    attr.attribute_name=name
    attr.location=(-412,345)
    mixed=nodes.new('ShaderNodeMixRGB')
    mixed.name='Individual shaft pigmentation'
    mixed.location=(-92,286)
    mixed.inputs[2].default_value=(*style['reflectance'],1.)
    shader.location.x+=130
    links.new(attr.outputs['Fac'],mixed.inputs[0])
    links.new(shader.inputs['Color'].links[0].from_socket,mixed.inputs[1])
    links.new(mixed.outputs['Color'],shader.inputs['Color'])


def install(settings,folder):
    from .common import read
    cfg=read(folder/'params.json')['material']
    if cfg.get('epidermis'):
        from .epidermis import install as install_film
        install_film(bpy.data.materials['Dermis • physical skin'],cfg)
    if settings.get('wall'):
        from .wall_nodes import install as wall
        wall(bpy.context.scene,settings['wall'])
    if settings.get('sensor'):
        from .probe_sensor import setup
        setup(bpy.context.scene,settings['sensor'])
    if settings.get('shaft'):
        shaft(settings['shaft'])
    if settings.get('filament'):
        from .filament import install as install_pigment
        install_pigment(settings['filament'])
    if settings.get('conjunctiva'):
        conjunctiva(settings['conjunctiva'])
    if settings.get('rolled_stock'):
        from .rim_section import install as roll
        roll(settings['rolled_stock'])
    if settings.get('canthal'):
        from .canthal import install as wet_corner
        wet_corner(settings['canthal'],folder)
    if settings.get('slats'):
        import math
        for i,angle in enumerate(settings['slats']['rolls'],settings['slats']['start']):
            ob=bpy.data.objects['Eyelight • %02d'%i]
            ob.data.shape='RECTANGLE'
            ob.rotation_euler.rotate_axis('Z',math.radians(angle))

    if settings.get('detailed'):
        from .detailed import install as install_detail
        install_detail(settings['detailed'],folder)


def conjunctiva(settings):
    opt=settings['model']
    for side,item in settings['fields'].items():
        path=CP/item['file']
        if digest(path)!=item['sha']:
            raise ValueError('Sclera file was changed after fitting')
        m=bpy.data.materials['Sclera.'+side]
        tree=m.node_tree
        s=tree.nodes['Principled BSDF']
        s.inputs['Roughness'].default_value=opt['sclera_roughness']
        s.inputs['Coat Roughness'].default_value=opt['coat_roughness']
        s.inputs['Subsurface Weight'].default_value=opt['sclera_scatter']
        texture=next(n for n in tree.nodes if n.type=='TEX_IMAGE')
        old=texture.image
        texture.image=bpy.data.images.load(str(path),check_existing=True)
        texture.label='Vessels and limbal transition'
        if old.users==0:
            bpy.data.images.remove(old)
        material=bpy.data.materials['Lacrimal lake.'+side]
        lake=material.node_tree.nodes['Principled BSDF']
        lake.inputs['Base Color'].default_value=(*opt['lacrimal'],1.)
        lake.inputs['Coat Weight'].default_value=.46
        lake.inputs['Coat Roughness'].default_value=.117
        lake.inputs['Subsurface Scale'].default_value=.00067
