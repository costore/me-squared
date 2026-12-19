"""Create editable native Curves, with per-point radius and strand pigmentation."""
import bpy
import numpy as np
from .common import CP,read
from . import scene

GROOM=CP/'07_groom'
PARAMS={
    'scalp':('Close crop',(.012,.0072,.0046),.39,.012),
    'brows':('Brows',(.018,.010,.0052),.43,.008),
    'lashes':('Eyelashes',(.006,.0038,.0022),.41,.0),
    'beard':('Moustache and stubble',(.016,.009,.0045),.46,.022),
    'vellus':('Vellus',(.15,.087,.040),.53,.04)}


def fibre(key,brightness=1.,options=None):
    options=options or {}
    title,color,roughness,silver=PARAMS[key]
    m=bpy.data.materials.new(title+' • fibre')
    m.diffuse_color=(*color,1.)
    m.use_nodes=True
    n=m.node_tree.nodes
    n.clear()
    output=n.new('ShaderNodeOutputMaterial')
    output.location=(485,50)
    shader=n.new('ShaderNodeBsdfHairPrincipled')
    shader.location=(100,80)
    shader.model=options.get('model','CHIANG')
    if shader.model=='HUANG':
        reflect=options.get('specular',{}).get(key,.72)
        shader.inputs['Reflection'].default_value=reflect
        shader.inputs['Secondary Reflection'].default_value=.83*reflect
        shader.inputs['Transmission'].default_value=.73
        shader.inputs['Aspect Ratio'].default_value=.89
        shader.inputs['IOR'].default_value=1.502
        silver*=.41
    shader.parametrization='COLOR'
    shader.inputs['Roughness'].default_value=roughness
    if shader.model=='CHIANG':
        shader.inputs['Radial Roughness'].default_value=roughness*.87
    shader.inputs['Random Roughness'].default_value=.16
    info=n.new('ShaderNodeHairInfo')
    info.location=(-520,60)
    ramp=n.new('ShaderNodeValToRGB')
    ramp.location=(-240,60)
    c=np.asarray(color)*brightness
    ramp.color_ramp.elements[0].color=(*c*.59,1.)
    ramp.color_ramp.elements[1].color=(*c*1.93,1.)
    if silver>0:
        ramp.color_ramp.elements.new(1.-silver).color=(*c*1.93,1.)
        ramp.color_ramp.elements[-1].color=(.24,.21,.181,1.)
    m.node_tree.links.new(info.outputs['Random'],ramp.inputs[0])
    m.node_tree.links.new(ramp.outputs['Color'],shader.inputs['Color'])
    m.node_tree.links.new(shader.outputs[0],output.inputs['Surface'])
    return m


def hair(options=None,bindings=None,source=None):
    options=options or {}
    source=source or GROOM
    objects=[]
    for key in read(source/'groom.json'):
        label=PARAMS[key][0]
        data=np.load(source/(key+'.npz'))
        pos=data['positions']
        if bindings is not None and key in bindings:
            pos=pos+bindings[key][:,None,:]
        radii=data['radii']*options.get(key+'_radius',1.)
        scale=options.get(key+'_length',1.)
        pos=pos[:,:1]+(pos-pos[:,:1])*scale
        curves=bpy.data.hair_curves.new(label)
        curves.add_curves([pos.shape[1]]*len(pos))
        curves.set_types(type='CATMULL_ROM')
        curves.attributes['position'].data.foreach_set('vector',np.ascontiguousarray(
            scene.world(pos),dtype='f').ravel())
        r=curves.attributes.new('radius','FLOAT','POINT')
        r.data.foreach_set('value',np.ascontiguousarray(radii*.001,dtype='f').ravel())
        obj=scene.link(label,curves,'04 • Groom')
        obj['region']=key
        obj['procedural']=True
        obj.data.materials.append(fibre(key,options.get(key+'_brightness',1.),options))
        objects.append(obj)
    return objects
