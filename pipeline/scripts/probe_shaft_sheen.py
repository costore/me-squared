"""Energy-conserving pale shaft response in a second lobe on the existing beard."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from scripts.common import CP,read,digest
from scripts.probe_facial_fibres import reader
from scripts import probe_relay


def shade(obj,style):
    mat=obj.data.materials[0]
    graph=mat.node_tree
    nodes,link=graph.nodes,graph.links.new
    out=next(n for n in nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output)
    base=out.inputs['Surface'].links[0].from_socket
    key='Pale shaft influence'
    if key in obj.data.attributes:
        raise ValueError('Duplicate secondary fibre treatment')
    weights=obj.data.attributes.new(key,'FLOAT','CURVE')
    def node(kind,loc,label):
        item=nodes.new('ShaderNode'+kind)
        item.name=item.label=label
        item.location=loc
        return item
    attr=node('Attribute',(365,-590),key)
    attr.attribute_name=key
    pale=node('BsdfHairPrincipled',(637,-470),'Light hair • cuticle')
    pale.model='HUANG'
    pale.parametrization='COLOR'
    tint=(*style['pigment'],1.)
    pale.inputs['Color'].default_value=tint
    for k,v in {'Reflection':1.,'Secondary Reflection':1.,'Transmission':.88,'IOR':1.525,
                 'Aspect Ratio':.934,'Random Roughness':style['random']}.items():
        pale.inputs[k].default_value=v
    scatter=node('BsdfDiffuse',(645,-265),'Light hair • multiple scattering')
    scatter.inputs['Roughness'].default_value=.31
    scatter.inputs['Color'].default_value=tint
    lobe=node('MixShader',(950,-306),'Light hair • energy split')
    link(pale.outputs[0],lobe.inputs[1])
    link(scatter.outputs[0],lobe.inputs[2])
    mix=node('MixShader',(1248,140),'Local pale shafts')
    out.location=(1548,140)
    link(base,mix.inputs[1])
    link(lobe.outputs[0],mix.inputs[2])
    link(attr.outputs['Fac'],mix.inputs[0])
    link(mix.outputs[0],out.inputs['Surface'])
    def set_weights(mask,settings):
        _,level,roughness,spread=settings
        if (not 0<=level<=1. or not .1<=roughness<=.6 or not 0.<=spread<=1.
               or mask.shape!=(len(obj.data.curves),) or not ((mask>=0)&(mask<=1)).all()):
            raise ValueError('Invalid lobe weights')
        pale.inputs['Roughness'].default_value=roughness
        lobe.inputs[0].default_value=spread
        expected=np.ascontiguousarray(level*mask,'f')
        weights.data.foreach_set('value',expected)
        obj.data.update_tag()
        bpy.context.view_layer.update()
        actual=np.empty_like(expected)
        weights.data.foreach_get('value',actual)
        if not np.array_equal(expected,actual):
            raise ValueError('Failed to install selected fibre weights')
        return dict(assigned=int((actual>0.).sum()),peak=float(actual.max()),
                    diffuse=lobe.inputs[0].default_value,roughness=pale.inputs['Roughness'].default_value)
    return set_weights


def controller(spec):
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='beard')
    fibres=reader('beard')
    apply=shade(obj,spec['style'])
    def trial(row):
        m=row['field']
        path=CP/m['file']
        if digest(path)!=m['sha']:
            raise ValueError('Changed pale shaft mask')
        hair=fibres(row['groom'])
        effect=apply(np.load(path),row['params'])
        return dict(settings=row['params'],effect=effect,groom=hair,mask=m['sha'])
    return trial


def measure(lab):
    spec=read(lab/'plan.json')
    r=bpy.context.scene.render
    if [r.resolution_x,r.resolution_y]!=spec['original']:
        raise ValueError('Wrong capture geometry')
    r.resolution_x,r.resolution_y=spec['resolution']
    probe_relay.study(lab,controller)


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]).resolve())
