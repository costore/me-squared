"""Extend fold normals and pigmentation toward the actual globe. Preserve vertices and wetness elsewhere."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import probe_plica_light as iris,scene
from scripts.common import read,digest,write

NORMAL='Plica • Globe normal'


def treat(side,profile):
    width,coverage,rounding,ratio,gloss,red=profile
    record=iris.material(side,profile[:2])
    tissue=bpy.data.objects['Medial canthus.'+side]
    globe=bpy.data.objects['Sclera.'+side]
    mat=tissue.active_material
    tree=mat.node_tree
    nodes=tree.nodes
    connect=tree.links.new
    bsdf=nodes['Principled BSDF']
    m=tissue.matrix_world.inverted()@globe.matrix_world.translation
    orientation=tissue.data.attributes.new(name=NORMAL,type='FLOAT_VECTOR',domain='POINT')
    scalars=np.array([(v.co-m).normalized() for v in tissue.data.vertices],'f')
    orientation.data.foreach_set('vector',scalars.ravel())
    def node(kind,title,x,y):
        k=nodes.new('ShaderNode'+kind)
        k.name=k.label='Junction • '+title
        k.location=(x,y)
        return k
    ramp=node('MapRange','Weight',-910,811)
    ramp.interpolation_type='SMOOTHSTEP'
    ramp.clamp=True
    ramp.inputs['From Min'].default_value=record['radius_mm']-.012
    ramp.inputs['From Max'].default_value=record['radius_mm']+width
    ramp.inputs['To Min'].default_value=1.
    ramp.inputs['To Max'].default_value=0.
    connect(nodes['Plica • Distance in mm'].outputs[0],ramp.inputs[0])
    def scale(label,gain,x,y):
        n=node('Math',label,x,y)
        n.operation='MULTIPLY'
        n.inputs[1].default_value=gain
        connect(ramp.outputs[0],n.inputs[0])
        return n.outputs[0]
    geo=node('NewGeometry','Outer layer',-1230,-952)
    a=node('Attribute','Spherical direction',-1250,-1413)
    a.attribute_name=orientation.name
    normal=node('VectorTransform','To world',-1021,-1403)
    normal.vector_type='NORMAL'
    normal.convert_from='OBJECT'
    normal.convert_to='WORLD'
    connect(a.outputs['Vector'],normal.inputs[0])
    mix=node('MixRGB','Direction',-727,-1178)
    mix.blend_type='MIX'
    connect(scale('Roundness',rounding,-928,-1083),mix.inputs[0])
    connect(geo.outputs['Normal'],mix.inputs[1])
    connect(normal.outputs[0],mix.inputs[2])
    unit=node('VectorMath','Unit vector',-492,-1120)
    unit.operation='NORMALIZE'
    connect(mix.outputs[0],unit.inputs[0])
    for label in ['Normal','Coat Normal']:
        connect(unit.outputs[0],bsdf.inputs[label])
    # Colour and gloss approach their new limits only at the tissue crossing.
    color=bsdf.inputs['Base Color']
    paint=node('MixRGB','Local colour',-307,740)
    paint.blend_type='MULTIPLY'
    connect(ramp.outputs[0],paint.inputs[0])
    connect(color.links[0].from_socket,paint.inputs[1])
    paint.inputs[2].default_value=(ratio*(1.+red),ratio*(1.-red*.36),ratio*(1.-red*.8),1.)
    connect(paint.outputs[0],color)
    for i,name in enumerate(['Specular IOR Level','Coat Weight']):
        out=bsdf.inputs[name]
        if out.is_linked:
            raise ValueError('Unregistered reflection')
        val=out.default_value
        q=node('Math',name,-615+231*i,1042)
        q.operation='MULTIPLY_ADD'
        q.inputs[1].default_value=gloss*val
        q.inputs[2].default_value=val
        q.use_clamp=True
        connect(ramp.outputs[0],q.inputs[0])
        connect(q.outputs[0],out)
    mat['Blend into globe']=rounding
    mat['Tissue adjustments']=profile
    return record


def inspect(profile):
    if not iris.state(profile[:2]):
        raise ValueError('Optical path changed')
    for side in 'RL':
        obj=bpy.data.objects['Medial canthus.'+side]
        mat=obj.active_material
        bsdf=mat.node_tree.nodes['Principled BSDF']
        if (NORMAL not in obj.data.attributes or
            not np.allclose(list(mat['Tissue adjustments']),profile,atol=1e-6) or
            any(not bsdf.inputs[k].links[0].from_node.name.startswith('Junction • ') for k in
               ['Base Color','Normal','Coat Normal','Specular IOR Level','Coat Weight'])):
            raise ValueError('Disconnected wet tissue')


def build(doc):
    data=read(doc)
    if (digest(__file__)!=data['solver'] or digest(iris.__file__)!=data['worker']
          or digest(bpy.data.filepath)!=data['input'] or not iris.state(None)):
        raise ValueError('Unexpected prior')
    settings=data['profile']
    details={k:treat(k,settings) for k in 'RL'}
    iris.cameras(bpy.context.scene)
    bpy.context.view_layer.update()
    bpy.context.preferences.filepaths.save_version=0
    model=doc.with_name('portrait.blend')
    scene.save(model,pack=False)
    bpy.ops.wm.open_mainfile(filepath=str(model),load_ui=False,use_scripts=False)
    bpy.context.view_layer.update()
    inspect(settings)
    if (iris.SECOND not in bpy.context.scene.objects or bpy.data.libraries or
        any(i.source=='FILE' and not i.packed_file for i in bpy.data.images)):
        raise ValueError('Unpacked asset')
    write(doc.with_name('saved.json'),dict(input=digest(doc),sha=digest(model),details=details))


if __name__=='__main__':
    build(Path(sys.argv[sys.argv.index('--')+1]))
