"""Local pigment and surface response for the nasal sector of the measured eyeballs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene,fornix as c,canthus_profile as shape,canthal,revision
from scripts.probe_medial_margin import macro,get,set_shape,digest_array
from scripts.common import digest,read,write


def localized(side,start):
    obj=bpy.data.objects['Sclera.'+side]
    xyz=np.array([obj.matrix_world@v.co for v in obj.data.vertices])@scene.BASIS*1000.
    w=np.ascontiguousarray(c.field(xyz,start,side),'f')
    if w.max()<.88 or w.mean()>.225 or not np.any(w==0.):
        raise ValueError('Scleral field could not be localized')
    mesh=obj.data
    band=mesh.attributes.new('Conjunctiva • medial transition','FLOAT','POINT')
    band.data.foreach_set('value',w)
    mesh.update()
    actual=np.empty_like(w)
    band.data.foreach_get('value',actual)
    if not np.array_equal(w,actual):
        raise ValueError('Unexpected globe response')
    tree=mesh.materials[0].node_tree
    ps=tree.nodes['Principled BSDF']
    slot=ps.inputs['Base Color']
    prev=slot.links[0].from_socket
    if prev.node.name!='Bilateral pigment balance':
        raise ValueError('Missing ocular calibration')
    attr=tree.nodes.new('ShaderNodeAttribute')
    attr.attribute_name=band.name
    attr.label='Medial sclera • nasal sector'
    attr.location=(ps.location.x-604,ps.location.y-470)
    gain=tree.nodes.new('ShaderNodeMath')
    gain.label='Conjunctival transition'
    gain.operation='MULTIPLY_ADD'
    gain.inputs[2].default_value=1.
    gain.location=(ps.location.x-422,ps.location.y-441)
    tone=tree.nodes.new('ShaderNodeVectorMath')
    tone.operation='SCALE'
    tone.location=(ps.location.x-212,ps.location.y-120)
    tree.links.new(attr.outputs['Fac'],gain.inputs[0])
    tree.links.new(gain.outputs[0],tone.inputs['Scale'])
    tree.links.new(prev,tone.inputs[0])
    tree.links.new(tone.outputs[0],slot)
    return gain.inputs[1],dict(mask=digest_array(actual),mean=float(w.mean()),
           vertices=int(len(w)),modified=int((w>0.).sum()))


def setup():
    items={}
    for side in 'RL':
        ob,base=get(side)
        layer=ob.data.color_attributes['Plica • vascular margin']
        if layer.domain!='POINT' or len(layer.data)!=336:
            raise ValueError('Missing original wet tissue layer')
        rgba=np.empty((len(layer.data),4),'f')
        layer.data.foreach_get('color',rgba.ravel())
        gain,band=localized(side,base[0].mean(axis=0))
        ps=ob.data.materials[0].node_tree.nodes['Principled BSDF']
        mix={'Coat Weight':-.84,'Coat Roughness':.53,'Roughness':.30,'Specular IOR Level':-.53}
        sockets={k:(ps.inputs[k],ps.inputs[k].default_value,s) for k,s in mix.items()}
        if any(item[0].is_linked for item in sockets.values()):
            raise ValueError('Cannot change a driven tear film')
        items[side]=(ob,base,layer,rgba,gain,band,sockets)
    def edit(trial):
        j,R,L,neck_r,neck_l,tip,soft=trial['params']
        if not 0.<=soft<=.6:
            raise ValueError('Invalid wet reflection')
        stats={}
        for side,(ob,base,layer,color,gain,band,sockets) in items.items():
            white,neck=(R,neck_r) if side=='R' else (L,neck_l)
            pts=shape.shape(base,shape.OPT['profiles'][j])
            set_shape(ob,pts)
            pigment=c.blend(color,white,neck,tip)
            layer.data.foreach_set('color',pigment.ravel())
            gain.default_value=white
            wet={}
            for name,(socket,initial,scale) in sockets.items():
                socket.default_value=initial*(1.+soft*scale)
                wet[name]=float(socket.default_value)
            ob.data.update()
            bpy.context.view_layer.update()
            actual=get(side)[1]
            retrieved=np.empty_like(pigment)
            layer.data.foreach_get('color',retrieved.ravel())
            if (not np.array_equal(retrieved,pigment) or not np.allclose(actual,pts,atol=2.e-5,rtol=0.)
                 or not np.allclose(actual[:,[0,-1]],base[:,[0,-1]],atol=1.e-6,rtol=0.)
                 or abs(gain.default_value-white)>1.e-6):
                raise ValueError('Mismatch between the measured and proposed transition')
            attach=canthal.attachment(actual,*canthal.globe(side))
            if attach['open_fraction'] or attach['max_edge_mm']>-.025:
                raise ValueError('Missing scleral attachment')
            stats[side]=dict(points=digest_array(actual),color=digest_array(retrieved),wet=wet,
                edge=attach,peak_mm=float(abs(actual-base).max()),band=band,gain=float(gain.default_value))
        return dict(settings=trial['params'],states=stats)
    return edit


def study(folder):
    doc=folder/'plan.json'
    spec=read(doc)
    s=bpy.context.scene
    r=s.render
    source=Path(bpy.data.filepath).resolve()
    if (spec['model']!=digest(source) or [r.resolution_x,r.resolution_y]!=spec['original']
         or r.resolution_percentage!=100 or s.camera.name!='Camera • reference'):
        raise ValueError('Camera or starting scene changed')
    if spec['eye']:
        box=macro(spec)
    else:
        r.resolution_x,r.resolution_y=spec['resolution']
        box=spec['box']
    if [r.resolution_x,r.resolution_y]!=spec['resolution']:
        raise ValueError('Incorrect diagnostic size')
    backend=scene.device()
    s.cycles.samples=spec['samples']
    s.cycles.seed=spec['seed']
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    r.use_persistent_data=True
    r.image_settings.color_depth='16'
    r.use_border=True
    r.use_crop_to_border=False
    x,y,u,v=box
    w,h=spec['resolution']
    if not (0<=x<u<=w and 0<=y<v<=h):
        raise ValueError('Invalid canthus exposure')
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=x/w,u/w,1.-v/h,1.-y/h
    apply=setup()
    record=[]
    for i,trial in enumerate(spec['trials']):
        image=folder/f'{i:03d}.png'
        receipt=image.with_suffix('.json')
        if not image.exists():
            operation=apply(trial)
            temp=image.with_suffix('.partial.png')
            scene.render(temp)
            write(receipt,dict(plan=digest(doc),number=i,sha=digest(temp),device=backend,
                    geometry=operation,box=box,lens=s.camera.data.lens,
                    gamma=s.view_settings.gamma,exposure=s.view_settings.exposure,view=s.camera.name,
                    position=[list(v) for v in s.camera.matrix_world]))
            temp.replace(image)
        row=read(receipt)
        if (row['plan']!=digest(doc) or row['sha']!=digest(image) or row['box']!=box
             or row['geometry']['settings']!=trial['params']):
            raise ValueError('Changed exposure')
        record.append(row)
        print('Medial',i,trial['params'],backend,flush=True)
    write(folder/'series.json',record)


def prepare(folder):
    src=Path(bpy.data.filepath).resolve().parent
    task=revision.request(src,folder)
    s=bpy.context.scene
    cfg=read(folder/'params.json')
    spec=cfg['native']['fornix']
    doc=folder/'bench/decision.json'
    info=read(doc)
    if (s['version']!=src.name or cfg['inherited'][-1]!=read(src/'params.json')['native']
         or info['source']!=task['model'] or digest(doc)!=spec['decision']
         or info['control']!=spec['control'] or s.camera.name!='Camera • reference'):
        raise ValueError('Mismatched measured medial transition')
    operation=setup()(spec['control'])
    if operation!=info['geometry']:
        raise ValueError('Changed conjunctival attachment')
    s['version']=folder.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.preferences.filepaths.save_version=0
    scene.save(folder/'portrait.blend')
    write(folder/'prepared.json',dict(input=task,sha=digest(folder/'portrait.blend'),
                      operations=['fornix'],statistics=operation))


if __name__=='__main__':
    op,f=sys.argv[sys.argv.index('--')+1:]
    {'study':study,'prepare':prepare}[op](Path(f).resolve())
