"""Select measured strand optics while retaining the underlying per-follicle pigment."""
import bpy
import math


OUTPUTS={
    'roughness':('Roughness',.08,.69),
    'reflection':('Reflection',0.,1.),
    'offset_deg':('Offset',-.5,6.),
    'secondary':('Secondary Reflection',0.,1.),
    'random':('Random Roughness',0.,.8),
    'transmission':('Transmission',0.,1.),
    'aspect':('Aspect Ratio',.58,1.),
}


def derive(request):
    slots={item.get('region'):item.data.materials[0] for item in bpy.data.objects
           if item.type=='CURVES' and item.get('region') and item.data.materials}
    curve=bpy.context.scene.cycles_curves
    shape=request.get('shape',curve.shape)
    if shape not in ('RIBBONS','THICK'):
        raise ValueError('Unsupported Cycles strand shape')
    actions=[]
    for key,spec in request.get('parts',{}).items():
        if key not in slots:
            raise ValueError('Unregistered hair region '+key)
        bsdf=next(n for n in slots[key].node_tree.nodes if n.bl_idname=='ShaderNodeBsdfHairPrincipled')
        if bsdf.model!='HUANG':
            raise ValueError('Requires microfacet hair BSDF')
        for var,num in spec.items():
            if var not in OUTPUTS:
                raise ValueError('Unexpected shaft parameter '+var)
            target,low,high=OUTPUTS[var]
            if not low<=num<=high:
                raise ValueError('Parameter outside optical range '+var)
            socket=bsdf.inputs[target]
            if socket.is_linked:
                raise ValueError('Would overwrite a connected input')
            actions.append((socket,math.radians(num) if var=='offset_deg' else num))
    return shape,actions


def shafts(request):
    shape,actions=derive(request)
    bpy.context.scene.cycles_curves.shape=shape
    for socket,value in actions:
        socket.default_value=value


def install(config,folder):
    if 'shafts' in config:
        shafts(config['shafts'])
    if 'coating' in config:
        coating(config['coating'])
    if 'frame' in config:
        from .frame_section import install as shape_frame
        shape_frame(config['frame'],folder)


def coating(config):
    """Set both physical lens faces consistently in measurements and in the saved scene."""
    graph=bpy.data.materials['AR • optical polymer'].node_tree
    glossy=next(n for n in graph.nodes if n.bl_idname=='ShaderNodeBsdfAnisotropic')
    if (not .05<=config['reflection']<=.72 or not .004<=config['roughness']<=.05 or
            any(not .45<=v<=1. for v in config['tint'])):
        raise ValueError('Unphysical lens setting')
    graph.nodes['AR reflectance'].inputs[1].default_value=config['reflection']
    glossy.inputs['Roughness'].default_value=config['roughness']
    glossy.inputs['Color'].default_value=(*config['tint'],1.)
