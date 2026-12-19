"""A finite studio surround catches camera and transmitted rays through the spectacles."""
import bpy
import numpy as np
from . import scene,studio

NAME='Surround • transmission'
RAMP='Surround gradient'


def update(s):
    if NAME not in bpy.data.objects:
        return
    wire=s.world.node_tree.nodes['Backdrop'].inputs['Color'].links[0].from_node
    response=bpy.data.objects[NAME].data.materials[0].node_tree.nodes[RAMP].color_ramp
    response.interpolation=wire.color_ramp.interpolation
    for out,original in zip(response.elements,wire.color_ramp.elements,strict=True):
        out.position=original.position
        out.color=original.color


def install(s):
    if NAME in bpy.data.objects:
        update(s)
        return bpy.data.objects[NAME]
    # Over three metres from the subject. The enclosing support is intentionally
    # unlit and non-shadowing. It never appears in the independent photo scene.
    vertices=np.asarray([[x,y,z] for z in (-3.1,3.1) for y in (-3.1,3.1) for x in (-3.1,3.1)])
    sides=np.array([[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]])
    material=bpy.data.materials.new(NAME)
    material.use_nodes=True
    material.cycles.emission_sampling='NONE'
    graph=material.node_tree
    nodes=graph.nodes
    nodes.clear()
    coords=nodes.new('ShaderNodeTexCoord')
    coords.location=(-831,180)
    length=nodes.new('ShaderNodeVectorMath')
    length.operation='DISTANCE'
    length.location=(-581,180)
    length.inputs[1].default_value=(.46,.53,0.)
    ramp=nodes.new('ShaderNodeValToRGB')
    ramp.name=RAMP
    ramp.location=(-347,174)
    energy=nodes.new('ShaderNodeEmission')
    energy.location=(53,137)
    energy.inputs['Strength'].default_value=s.world.node_tree.nodes['Backdrop'].inputs['Strength'].default_value
    out=nodes.new('ShaderNodeOutputMaterial')
    out.location=(310,160)
    for a,b in [(coords.outputs['Window'],length.inputs[0]),(length.outputs['Value'],ramp.inputs[0]),
               (ramp.outputs['Color'],energy.inputs[0]),(energy.outputs[0],out.inputs[0])]:
        graph.links.new(a,b)
    # Leave the measured HDR environment available to deeper optical paths
    # including corneal light returning through both spectacle interfaces.
    path=nodes.new('ShaderNodeLightPath')
    path.location=(-612,-180)
    depth=nodes.new('ShaderNodeMath')
    depth.operation='GREATER_THAN'
    depth.inputs[1].default_value=2.5
    depth.location=(-197,-132)
    clear=nodes.new('ShaderNodeBsdfTransparent')
    clear.location=(69,-87)
    gate=nodes.new('ShaderNodeMixShader')
    gate.location=(344,168)
    out.location=(563,155)
    graph.links.new(path.outputs['Ray Depth'],depth.inputs[0])
    graph.links.new(depth.outputs[0],gate.inputs[0])
    graph.links.new(energy.outputs[0],gate.inputs[1])
    graph.links.new(clear.outputs[0],gate.inputs[2])
    graph.links.new(gate.outputs[0],out.inputs[0])
    obj=scene.mesh(NAME,vertices,sides,studio.LIGHTS,material=material,smooth=False)
    obj.display_type='BOUNDS'
    obj.hide_select=True
    obj.visible_diffuse=False
    obj.visible_glossy=False
    obj.visible_transmission=True
    obj.visible_shadow=False
    obj.visible_volume_scatter=False
    obj['lighting_only']=True
    update(s)
    return obj
