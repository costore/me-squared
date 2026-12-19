"""Spatially independent fibre coloration and controlled multiple scattering on pale hairs."""
import numpy as np
import bpy
from .common import CP,digest


def color(obj,pigment,settings):
    if (pigment.shape!=(len(obj.data.curves),) or not np.isfinite(pigment).all()
            or np.any((pigment<0)|(pigment>1))):
        raise ValueError('Curve attributes must be finite and between 0 and 1')
    attr=obj.data.attributes.new('Filament pigment','FLOAT','CURVE')
    attr.data.foreach_set('value',np.ascontiguousarray(pigment,'f'))
    material=obj.data.materials[0]
    graph=material.node_tree
    shader=next(n for n in graph.nodes if n.bl_idname=='ShaderNodeBsdfHairPrincipled')
    output=next(n for n in graph.nodes if n.type=='OUTPUT_MATERIAL')
    shader.inputs['Roughness'].default_value=settings['roughness']
    shader.inputs['Random Roughness'].default_value=.264
    shader.location=(310,87)
    output.location=(1010,128)
    value=graph.nodes.new('ShaderNodeAttribute')
    value.attribute_name=attr.name
    value.location=(-340,427)
    ramp=graph.nodes.new('ShaderNodeMixRGB')
    ramp.location=(32,280)
    ramp.name='Filament reflectance'
    ramp.inputs[2].default_value=(*settings['pigment'],1.)
    graph.links.new(value.outputs['Fac'],ramp.inputs[0])
    graph.links.new(shader.inputs['Color'].links[0].from_socket,ramp.inputs[1])
    graph.links.new(ramp.outputs[0],shader.inputs['Color'])
    # The small diffuse lobe approximates local multiple scattering in pale shafts.
    # It shares the physical scene illumination and does not emit light.
    diffuse=graph.nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.location=(396,382)
    diffuse.inputs['Roughness'].default_value=.44
    graph.links.new(ramp.outputs[0],diffuse.inputs['Color'])
    weight=graph.nodes.new('ShaderNodeMath')
    weight.operation='MULTIPLY'
    weight.inputs[1].default_value=settings['scatter']
    weight.location=(379,592)
    graph.links.new(value.outputs['Fac'],weight.inputs[0])
    mix=graph.nodes.new('ShaderNodeMixShader')
    mix.location=(754,125)
    graph.links.new(weight.outputs[0],mix.inputs[0])
    graph.links.new(shader.outputs[0],mix.inputs[1])
    graph.links.new(diffuse.outputs[0],mix.inputs[2])
    graph.links.new(mix.outputs[0],output.inputs['Surface'])


def install(fields):
    for system,style in fields.items():
        path=CP/style['file']
        if digest(path)!=style['sha']:
            raise ValueError('Missing or altered filament pigmentation')
        obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')==system)
        color(obj,np.load(path),style)
