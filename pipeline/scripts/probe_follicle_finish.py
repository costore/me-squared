"""Blender-native material and radius controls attached to the recovered eyelids."""
import bpy,numpy as np
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene,probe_ring_portrait as bench,probe_iris_flash as bank,follicle_atlas as atlas
from scripts.common import ROOT,digest,read,write
from scripts.build_skin_material import MAIN

DISPLAY='Lid • follicle field'


def switch(tree,socket,outgoing):
    # A socket may already be driven by the original appearance.
    if not socket.is_linked:
        raise ValueError('Unexpected unlinked material')
    tree.links.new(outgoing,socket)


def new_node(t,kind,label,x,y):
    n=t.nodes.new('ShaderNode'+kind)
    n.name=n.label=label
    n.location=(x,y)
    n.width=190
    return n


def skin(settings):
    spec=settings['atlas']
    p=settings['params']
    path=ROOT/spec['atlas']
    if digest(path)!=spec['image']:
        raise ValueError('Different follicle map')
    image=bpy.data.images.load(str(path),check_existing=False)
    image.colorspace_settings.name='Non-Color'
    image.name='Emergence • inferred on 462 roots'
    image.pack()
    tree=bpy.data.objects[MAIN].active_material.node_tree
    bsdf=tree.nodes['Skin']
    box=new_node(tree,'Group',DISPLAY,102,686)
    box.width=225
    box.location=bsdf.location.x-314,bsdf.location.y+120
    bsdf.location.x+=235
    next(n for n in tree.nodes if n.type=='OUTPUT_MATERIAL').location.x+=245
    t=bpy.data.node_groups.new('Dermis • eyelash emergence','ShaderNodeTree')
    box.node_tree=t
    channels={'Base Color':'Color','Roughness':'Float','Normal':'Vector'}
    for io in ('INPUT','OUTPUT'):
        for key,kind in channels.items():
            t.interface.new_socket(name=key,in_out=io,socket_type='NodeSocket'+kind)
    for key,value in [('Pigment',p['pigment']),('Height (µm)',p['microns']),('Wetness',p['wet'])]:
        port=t.interface.new_socket(name=key,in_out='INPUT',socket_type='NodeSocketFloat')
        port.min_value=0.
        port.max_value=40. if 'Height' in key else 1.
        port.default_value=value
        box.inputs[key].default_value=value
    a=t.nodes.new('NodeGroupInput')
    b=t.nodes.new('NodeGroupOutput')
    a.location=(-85,626)
    b.location=(1020,280)
    for k in channels:
        upstream=bsdf.inputs[k].links[0].from_socket
        tree.links.new(upstream,box.inputs[k])
        switch(tree,bsdf.inputs[k],box.outputs[k])
    node=lambda *args:new_node(t,*args)
    link=t.links.new
    tex=node('UVMap','Surface coordinates',-1460,140)
    tex.uv_map='Portrait'
    bounds=spec['plan']['settings']['bounds']
    origin=node('VectorMath','Eyelid patch',-1210,140)
    origin.operation='SUBTRACT'
    link(tex.outputs[0],origin.inputs[0])
    origin.inputs[1].default_value=(*bounds[:2],0.)
    scale=node('VectorMath','Local coverage',-967,140)
    scale.operation='MULTIPLY'
    link(origin.outputs[0],scale.inputs[0])
    scale.inputs[1].default_value=(*(1./(np.array(bounds[2:])-bounds[:2])),1.)
    field=node('TexImage','Pigment   /   rim   /   wetness',-708,140)
    field.image=image
    field.interpolation='Linear'
    field.extension='EXTEND'
    link(scale.outputs[0],field.inputs[0])
    split=node('SeparateXYZ','Relief atlas',-434,140)
    link(field.outputs[0],split.inputs[0])
    strength=node('Math','Pigment',181,270)
    strength.operation='MULTIPLY'
    link(split.outputs[0],strength.inputs[0])
    link(a.outputs['Pigment'],strength.inputs[1])
    shade=node('MixRGB','Root pigment',677,710)
    shade.blend_type='MULTIPLY'
    link(strength.outputs[0],shade.inputs[0])
    link(a.outputs['Base Color'],shade.inputs[1])
    shade.inputs[2].default_value=(*settings['darkening'],1.)
    link(shade.outputs[0],b.inputs['Base Color'])
    damp=node('Math','Gloss',170,-248)
    damp.operation='MULTIPLY_ADD'
    damp.inputs[2].default_value=1.
    minus=node('Math','Reduce roughness',-93,-228)
    minus.operation='MULTIPLY'
    minus.inputs[1].default_value=-1.
    link(a.outputs['Wetness'],minus.inputs[0])
    link(split.outputs[2],damp.inputs[0])
    link(minus.outputs[0],damp.inputs[1])
    rough=node('Math','Damp skin',672,370)
    rough.operation='MULTIPLY'
    link(a.outputs['Roughness'],rough.inputs[0])
    link(damp.outputs[0],rough.inputs[1])
    link(rough.outputs[0],b.inputs['Roughness'])
    unit=node('Math','Microns to metres',174,-10)
    unit.operation='MULTIPLY'
    link(a.outputs['Height (µm)'],unit.inputs[0])
    unit.inputs[1].default_value=1.e-6
    detail=node('Bump','Raised root margin',678,23)
    detail.inputs['Strength'].default_value=.83
    link(split.outputs[1],detail.inputs['Height'])
    link(a.outputs['Normal'],detail.inputs['Normal'])
    link(unit.outputs[0],detail.inputs['Distance'])
    link(detail.outputs[0],b.inputs['Normal'])
    return image.name


def shaft(spec):
    obj=bpy.data.objects['Eyelashes']
    material=obj.active_material
    p=spec['params']
    t=material.node_tree
    source=next(n for n in t.nodes if n.type=='HAIR_INFO')
    hair=next(n for n in t.nodes if n.bl_idname=='ShaderNodeBsdfHairPrincipled')
    ramp=new_node(t,'MapRange','Follicle • keratin transition',-244,-305)
    ramp.interpolation_type='SMOOTHSTEP'
    ramp.clamp=True
    for key,v in zip(['From Min','From Max','To Min','To Max'],[*spec['gradient'],p['warmth'],0.]):
        ramp.inputs[key].default_value=v
    t.links.new(source.outputs['Intercept'],ramp.inputs[0])
    warm=new_node(t,'MixRGB','Follicle • warmth',100,32)
    warm.blend_type='ADD'
    warm.inputs[2].default_value=(*spec['colour'],1.)
    t.links.new(ramp.outputs[0],warm.inputs[0])
    t.links.new(hair.inputs['Color'].links[0].from_socket,warm.inputs[1])
    switch(t,hair.inputs['Color'],warm.outputs[0])
    hair.location.x+=260.
    next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL').location.x+=260.
    body=ROOT/spec['atlas']['geometry']
    if digest(body)!=spec['atlas']['plan']['contacts']:
        raise ValueError('Wrong shaft lengths')
    with np.load(body) as z:
        xyz=np.empty_like(z['p'],'f')
        obj.data.attributes['position'].data.foreach_get('vector',xyz.ravel())
        if np.max(abs(xyz*1000.-z['p']))>.00008:
            raise ValueError('Hair roots moved')
        n,k=xyz.shape[:2]
        arc=z['arc'][:,::(z['arc'].shape[1]-1)//(k-1)]
        factor=atlas.multiplier(arc,z['contact'],p['base'],p['taper'])
        a=obj.data.attributes['radius'].data
        r=np.empty(len(a),'f')
        a.foreach_get('value',r)
        if np.max(abs(r*1000.-z['r'].ravel()))>1.e-5:
            raise ValueError('Unregistered diameters')
        a.foreach_set('value',np.ascontiguousarray(r*factor.ravel(),'f'))


def describe(expected):
    s=bpy.context.scene
    lash=bpy.data.objects['Eyelashes']
    m=bpy.data.objects[MAIN].active_material.node_tree
    box=m.nodes.get(DISPLAY)
    info=bench.pose(s)
    target=expected['pose']
    if box is not None:
        img=box.node_tree.nodes['Pigment   /   rim   /   wetness'].image
        if (img.packed_file is None or hashlib.sha256(img.packed_file.data).hexdigest()!=expected['atlas']['image']
            or any(m.nodes['Skin'].inputs[k].links[0].from_node!=box for k in ('Base Color','Normal','Roughness'))):
            raise ValueError('Unpacked root or unused material')
        info['images'].remove(img.name)
        for key,name in [('pigment','Pigment'),('microns','Height (µm)'),('wet','Wetness')]:
            if abs(box.inputs[name].default_value-expected['params'][key])>1.e-5:
                raise ValueError('Missed control '+key)
        t=lash.active_material.node_tree
        if not t.nodes['Follicle • warmth'].outputs[0].is_linked:
            raise ValueError('Missing fibre input')
    if info!=target:
        raise ValueError('Moved lights '+str([k for k in info if info[k]!=target[k]]))
    r=lash.data.attributes['radius'].data
    a=np.empty(len(r),'f')
    r.foreach_get('value',a)
    return dict(count=len(lash.data.curves),hidden=lash.hide_render,coated=box is not None,
           radii=hashlib.sha256(a.tobytes()).hexdigest())


def design(doc):
    plan=read(doc)
    if (digest(__file__)!=plan['worker'] or digest(bpy.data.filepath)!=plan['source']
            or digest(bench.__file__)!=plan['rig']):
        raise ValueError('Unknown macro')
    if plan['params']:
        skin(plan)
        shaft(plan)
    if plan['label']=='bare':
        bpy.data.objects['Eyelashes'].hide_render=True
    bpy.context.view_layer.update()
    before=describe(plan)
    bpy.context.preferences.filepaths.save_version=0
    dest=doc.parent/'portrait.blend'
    scene.save(dest,pack=False)
    bpy.ops.wm.open_mainfile(filepath=str(dest),load_ui=False,use_scripts=False)
    bpy.context.view_layer.update()
    if describe(plan)!=before:
        raise ValueError('Contact material changed')
    write(doc.with_name('saved.json'),dict(before,input=digest(doc),sha=digest(dest)))


def shoot(doc):
    recipe=read(doc)
    plan=read(doc.parent.parent/'design.json')
    registered=read(doc.parent.parent/'saved.json')
    if (digest(__file__)!=plan['worker'] or digest(bpy.data.filepath)!=recipe['model']
        or recipe['model']!=registered['sha'] or describe(plan)['radii']!=registered['radii']):
        raise ValueError('Changed material or exposure')
    s=bpy.context.scene
    config=recipe['sensor']
    s.render.resolution_x=config['width']
    s.render.resolution_y=round(.65*config['width'])
    bank.border(s,config['crop'])
    c=s.cycles
    c.samples=config['samples']
    c.use_adaptive_sampling=c.use_animated_seed=False
    c.use_denoising=True
    c.denoiser='OPENIMAGEDENOISE'
    c.seed=config['seed']
    device=scene.device()
    src=doc.with_name('developing.png')
    scene.render(src)
    dest=doc.with_name('eye.png')
    src.replace(dest)
    write(doc.with_name('receipt.json'),dict(input=digest(doc),engine=device,image=digest(dest),seed=c.seed,spp=c.samples))


if __name__=='__main__':
    action,doc=sys.argv[sys.argv.index('--')+1:]
    (design if action=='design' else shoot)(Path(doc))
