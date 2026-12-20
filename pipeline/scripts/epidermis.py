"""Physical film on top of the fitted skin. All fields are linear scalars."""
import bpy
from .common import CP,digest


def install(mat,cfg,sculpt=False):
    opt=cfg['epidermis']
    path=CP/opt['map']
    if digest(path)!=opt['sha']:
        raise ValueError('Epidermal response changed since calibration')
    tree=mat.node_tree
    nodes=tree.nodes
    link=tree.links.new
    tex=nodes.new('ShaderNodeTexImage')
    tex.name=tex.label='Epidermal film'
    tex.width=240
    tex.location=(-1050,1370)
    tex.image=bpy.data.images.load(str(path),check_existing=True)
    tex.image.colorspace_settings.name='Non-Color'
    tex.extension='EXTEND'
    split=nodes.new('ShaderNodeSeparateColor')
    split.mode='RGB'
    split.name=split.label='Relief • weight • roughness'
    split.location=(-570,1250)
    split.width=210
    link(nodes['Portrait UV'].outputs['UV'],tex.inputs['Vector'])
    link(tex.outputs['Color'],split.inputs[0])
    if not sculpt:
        link(split.outputs['Red'],nodes['Tangent relief'].inputs['Strength'])
    skin=nodes['Skin']
    link(split.outputs['Green'],skin.inputs['Coat Weight'])
    link(split.outputs['Blue'],skin.inputs['Coat Roughness'])
    skin.inputs['Coat IOR'].default_value=opt['ior']
    link(skin.inputs['Normal'].links[0].from_socket,skin.inputs['Coat Normal'])
    if opt.get('detail'):
        field=CP/opt['detail']['map']
        if digest(field)!=opt['detail']['sha']:
            raise ValueError('Tangent field changed since fitting')
        micro=nodes['micro_normal']
        old=micro.image
        micro.image=bpy.data.images.load(str(field),check_existing=True)
        micro.image.colorspace_settings.name='Non-Color'
        micro.label='Inferred microrelief'
        if not old.users:
            bpy.data.images.remove(old)
