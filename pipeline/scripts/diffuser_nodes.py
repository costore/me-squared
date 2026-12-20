"""Editable Cycles lamp falloff, using actual light surface coordinates."""
def install(lamp,spec):
    a=lamp.data
    if a.type!='AREA' or a.shape!='RECTANGLE' or a.use_nodes:
        raise ValueError('New rectangular area light required')
    if not spec['amount']:
        return
    a.size*=spec['scale']
    a.size_y*=spec['scale']
    a.use_nodes=True
    nodes=a.node_tree.nodes
    link=a.node_tree.links.new
    nodes.clear()
    def add(kind,title,x,y):
        node=nodes.new('ShaderNode'+kind)
        node.name=node.label=title
        node.location=(x,y)
        return node
    pos=add('NewGeometry','Light face',-1020,230)
    axes=add('SeparateXYZ','Rectangular domain',-792,232)
    link(pos.outputs['Parametric'],axes.inputs[0])
    def curve(axis,h):
        delta=add('Math',axis+' offset',-573,h)
        delta.operation='SUBTRACT'
        link(axes.outputs[axis],delta.inputs[0])
        delta.inputs[1].default_value=.5
        dist=add('Math',axis+' radius',-370,h)
        dist.operation='ABSOLUTE'
        link(delta.outputs[0],dist.inputs[0])
        ramp=add('MapRange',axis+' falloff',-160,h)
        ramp.clamp=True
        ramp.interpolation_type='SMOOTHERSTEP'
        link(dist.outputs[0],ramp.inputs['Value'])
        ramp.inputs['From Min'].default_value=.5-spec['margin']
        ramp.inputs['From Max'].default_value=.5
        ramp.inputs['To Min'].default_value=1.
        ramp.inputs['To Max'].default_value=0.
        return ramp.outputs['Result']
    aperture=add('Math','Softbox',60,180)
    aperture.operation='MULTIPLY'
    link(curve('X',300),aperture.inputs[0])
    link(curve('Y',-65),aperture.inputs[1])
    gain=add('Math','Normalised power',259,173)
    gain.operation='MULTIPLY_ADD'
    link(aperture.outputs[0],gain.inputs[0])
    gain.inputs[1].default_value=spec['amount']*spec['boost']
    gain.inputs[2].default_value=1.-spec['amount']
    light=add('Emission','Diffusion',467,212)
    light.inputs['Color'].default_value=(1.,1.,1.,1.)
    link(gain.outputs[0],light.inputs['Strength'])
    out=add('OutputLight','Lamp',673,213)
    link(light.outputs['Emission'],out.inputs['Surface'])
    a['apron_width']=spec['margin']
    a['power_mix']=spec['amount']
    a['size_correction']=spec['scale']
