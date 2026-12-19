"""Smooth reference-camera background interpolation in the World material."""
def install(s,spec):
    data=spec['coefficients']
    tree=s.world.node_tree
    n=tree.nodes
    link=tree.links.new
    coords=n.new('ShaderNodeTexCoord')
    coords.location=(-1830,-1150)
    split=n.new('ShaderNodeSeparateXYZ')
    split.location=(-1570,-1150)
    link(coords.outputs['Window'],split.inputs[0])
    def mix(channel,one,two,x,y):
        node=n.new('ShaderNodeMixRGB')
        node.location=(x,y)
        node.label='Wall radiance'
        link(split.outputs[channel],node.inputs[0])
        if channel=='X':
            node.inputs[1].default_value=(*one,1.)
            node.inputs[2].default_value=(*two,1.)
        else:
            link(one,node.inputs[1])
            link(two,node.inputs[2])
        return node.outputs[0]
    rows=[mix('X',data[2*i],data[2*i+1],-1320,-820-306*i) for i in range(3)]
    left=mix('Y',rows[0],rows[1],-1030,-916)
    right=mix('Y',rows[1],rows[2],-1030,-1248)
    color=mix('Y',left,right,-775,-1072)
    link(color,n['Backdrop'].inputs['Color'])
