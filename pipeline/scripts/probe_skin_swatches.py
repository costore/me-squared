"""New tangent detail is explicitly synthetic, optional, and independent from the photo albedo."""
from pathlib import Path
import sys,time,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,bpy
from scripts import scene,render,probe_iris_flash as border
from scripts.common import ROOT,read,write,digest
from scripts.build_skin_material import MAIN

GROUP='Skin • Fine surface (inferred)'
PASS={'Base Color':'Color','Roughness':'Float','Normal':'Vector','Coat Normal':'Vector'}


def check_mesh(head,data):
    key=head.data.shape_keys.key_blocks['Photo expression']
    q=head.data
    if (len(q.vertices)!=len(data['posed']) or len(q.loops)!=data['faces'].size or
        q.uv_layers.active.name!='Portrait' or q.uv_layers['Portrait'].active_render is not True):
        raise ValueError('Unregistered head topology or UV')
    coords=np.empty(len(q.vertices)*3,'f')
    key.data.foreach_get('co',coords)
    err=abs(1000.*coords.reshape(-1,3)-scene.world(data['posed'])*1000.)
    ids=np.empty(len(q.loops),'i')
    q.loops.foreach_get('vertex_index',ids)
    if np.max(err)>.000074 or not np.array_equal(data['faces'].ravel(),ids):
        raise ValueError('Unexpected topology in the skin chart '+str(np.max(err)))
    return float(err.max())


def install_coordinates(head,layout):
    surface=head.data
    if digest(ROOT/layout['uv'])!=layout['geometry'] or len(surface.uv_layers)!=1:
        raise ValueError('Chart changed or already installed')
    with np.load(ROOT/layout['uv']) as data:
        check_mesh(head,data)
        for key,label in [('uv','primary'),('nasal','nose')]:
            target=surface.uv_layers.new(name=layout[label],do_init=False)
            target.data.foreach_set('uv',np.ascontiguousarray(data[key][data['faces']],'f').ravel())
        field=surface.attributes.new(name=layout['weights'],type='FLOAT_VECTOR',domain='POINT')
        vals=np.c_[data['weight'],data['blend'],np.zeros(len(data['weight']))]
        field.data.foreach_set('vector',np.ascontiguousarray(vals,'f').ravel())
    surface.uv_layers['Portrait'].active=True
    surface.uv_layers['Portrait'].active_render=True
    surface.update()


def install(change):
    head=bpy.data.objects[MAIN]
    layout=change['atlas']
    values=change['controls']
    labels=change['keys']
    if len(values)!=4 or len(labels)!=5 or digest(ROOT/layout['image'])!=layout['pattern']:
        raise ValueError('Unexpected fine layer')
    install_coordinates(head,layout)
    tex=bpy.data.images.load(str(ROOT/layout['image']),check_existing=False)
    tex.name='Furrows • Synthetic surface'
    tex.colorspace_settings.name='Non-Color'
    tex.pack()
    tex.filepath='//maps/Furrows.png'
    tex['Channels']='R relief, G absorption, B roughness. Linear data.'
    tex['Origin']='Procedural. The photo does not resolve the individual pore sites.'
    tree=head.active_material.node_tree
    skin=tree.nodes['Skin']
    if GROUP in tree.nodes or any(not skin.inputs[k].is_linked for k in PASS):
        raise ValueError('Cannot register skin layer')
    net=bpy.data.node_groups.new(GROUP,'ShaderNodeTree')
    for k,typ in PASS.items():
        net.interface.new_socket(name=k,in_out='INPUT',socket_type='NodeSocket'+typ)
        net.interface.new_socket(name=k,in_out='OUTPUT',socket_type='NodeSocket'+typ)
    net.interface.new_socket(name='Region',in_out='INPUT',socket_type='NodeSocketFloat')
    for label,value,top in zip(labels,[1.,*values],[1.,120.,1.,.8,1.],strict=True):
        adjustment=net.interface.new_socket(name=label,in_out='INPUT',socket_type='NodeSocketFloat')
        adjustment.min_value=0.
        adjustment.max_value=top
        adjustment.default_value=value
    box=tree.nodes.new('ShaderNodeGroup')
    box.node_tree=net
    box.label=box.name=GROUP
    box.use_custom_color=True
    box.color=(.12,.33,.30)
    box.width=263
    # Reserve a new column and keep all original upstream connections.
    box.location=(skin.location.x+42,skin.location.y)
    for n in list(tree.nodes):
        if n in (skin,tree.nodes['Output']):
            n.location.x+=440.
    for k in PASS:
        tree.links.new(skin.inputs[k].links[0].from_socket,box.inputs[k])
        tree.links.new(box.outputs[k],skin.inputs[k])
    tree.links.new(tree.nodes['Regional pore weight'].outputs['Color'],box.inputs['Region'])
    nodes=net.nodes
    link=net.links.new
    def node(kind,name,x,y):
        q=nodes.new(('' if kind.startswith('Node') else 'ShaderNode')+kind)
        q.location=(x,y)
        q.label=q.name=name
        return q
    def math(name,op,x,y,*args):
        term=node('Math',name,x,y)
        term.operation=op
        for i,value in enumerate(args):
            if isinstance(value,(float,int)):
                term.inputs[i].default_value=value
            else:
                link(value,term.inputs[i])
        return term.outputs[0]
    raw=node('NodeGroupInput','Original skin',-1900,300)
    raw.width=182.
    output=node('NodeGroupOutput','Surface',1450,278)
    source=node('Attribute','Chart support',-1895,-133)
    source.attribute_name=layout['weights']
    split=node('SeparateXYZ','Presence and crossfade',-1594,-105)
    link(source.outputs['Vector'],split.inputs[0])
    maps=[]
    for i,key in enumerate(['primary','nose']):
        x0=-1935+i*70
        y0=1242-i*450
        layer=node('UVMap',layout[key],x0,y0)
        layer.uv_map=layout[key]
        color=node('TexImage','Inferred detail • '+key,x0+234,y0)
        color.image=tex
        color.interpolation='Linear'
        color.extension='EXTEND'
        link(layer.outputs['UV'],color.inputs['Vector'])
        maps.append(color.outputs['Color'])
    join=node('MixRGB','Alar crossfade',-1124,1084)
    link(split.outputs['Y'],join.inputs[0])
    for i,m in enumerate(maps):
        link(m,join.inputs[i+1])
    decoded=node('SeparateColor','Height • Absorption • Roughness',-888,1084)
    decoded.mode='RGB'
    link(join.outputs[0],decoded.inputs[0])
    regional=math('Fitted distribution','MULTIPLY',-1255,107,raw.outputs['Region'],split.outputs['X'])
    intensity=math('Fine layer weight','MULTIPLY',-1044,113,regional,raw.outputs[labels[0]])
    for i,(k,name) in enumerate([(1,'Absorption'),(2,'Roughness')]):
        yy=930-i*331
        q=math(name+' offset','SUBTRACT',-628,yy,decoded.outputs[k],128./255.)
        gain=math(name+' gain','MULTIPLY',-400,yy,q,raw.outputs[labels[k+1]])
        f=math(name+' field','MULTIPLY',-141,yy,gain,intensity)
        if i==0:
            tint=math('Local transmission','SUBTRACT',107,yy,1.,f)
            out=node('VectorMath','Retain pigment hue',376,yy)
            out.operation='SCALE'
            link(raw.outputs['Base Color'],out.inputs[0])
            link(tint,out.inputs['Scale'])
            link(out.outputs[0],output.inputs['Base Color'])
        else:
            final=math('Rough surface','ADD',190,yy,raw.outputs['Roughness'],f)
            final.node.use_clamp=True
            link(final,output.inputs['Roughness'])
    microns=math('µm to metres','MULTIPLY',-344,-291,raw.outputs[labels[1]],.000001)
    clear=math('Film detail','MULTIPLY',-116,-486,intensity,raw.outputs[labels[4]])
    for i,k in enumerate(['Normal','Coat Normal']):
        b=node('Bump','New '+k,282+275*i,-41-348*i)
        link(decoded.outputs[0],b.inputs['Height'])
        link(intensity if i==0 else clear,b.inputs['Strength'])
        link(microns,b.inputs['Distance'])
        link(raw.outputs[k],b.inputs['Normal'])
        link(b.outputs[0],output.inputs[k])
    head['Synthetic fine detail']='Set Intensity to zero in '+GROUP+' to disable this pass.'
    return inspect(change)


def inspect(change):
    obj=bpy.data.objects[MAIN]
    tree=obj.active_material.node_tree
    layout=change['atlas']
    with np.load(ROOT/layout['uv']) as data:
        err=check_mesh(obj,data)
        for key,name in [('uv','primary'),('nasal','nose')]:
            value=np.empty(len(obj.data.loops)*2,'f')
            obj.data.uv_layers[layout[name]].data.foreach_get('uv',value)
            if not np.array_equal(value,data[key][data['faces']].ravel()):
                raise ValueError('UV changed')
    weight=obj.data.attributes[layout['weights']]
    box=tree.nodes[GROUP]
    prefs=[box.inputs[k].default_value for k in change['keys']]
    if (weight.domain!='POINT' or weight.data_type!='FLOAT_VECTOR' or len(weight.data)!=len(obj.data.vertices)
        or any(tree.nodes['Skin'].inputs[k].links[0].from_node!=box for k in PASS)
        or not np.allclose(prefs,[1.,*change['controls']])):
        raise ValueError('Displaced material controls')
    images=[n.image for n in box.node_tree.nodes if n.type=='TEX_IMAGE']
    if (len(images)!=2 or images[0]!=images[1] or images[0].colorspace_settings.name!='Non-Color'
        or images[0].packed_file is None or hashlib.sha256(images[0].packed_file.data).hexdigest()!=layout['pattern']):
        raise ValueError('Detached surface atlas')
    return dict(settings=prefs,atlas=layout['pattern'],pose_error_mm=err,mask=weight.name,group=box.name)


def portable():
    if bpy.data.libraries or any(i.source=='FILE' and not i.packed_file for i in bpy.data.images):
        raise ValueError('External texture reference')


def setup(doc):
    plan=read(doc)
    if digest(__file__)!=plan['worker'] or digest(bpy.data.filepath)!=plan['input']:
        raise ValueError('Unregistered source for dermal study')
    portable()
    before=install(plan['change'])
    bpy.context.view_layer.update()
    dest=doc.with_name('portrait.blend')
    bpy.context.preferences.filepaths.save_version=0
    scene.save(dest,pack=False)
    bpy.ops.wm.open_mainfile(filepath=str(dest),load_ui=False,use_scripts=False)
    bpy.context.view_layer.update()
    portable()
    if inspect(plan['change'])!=before:
        raise ValueError('Unable to reproduce surface after saving')
    write(doc.with_name('saved.json'),dict(before,input=digest(doc),sha=digest(dest)))


def capture(doc):
    plan=read(doc)
    if (digest(__file__)!=plan['worker'] or digest(bpy.data.filepath)!=plan['model']
        or digest(render.__file__)!=plan['renderer'] or digest(border.__file__)!=plan['camera']):
        raise ValueError('Unverified capture settings')
    portable()
    if plan['change']:
        inspect(plan['change'])
    elif GROUP in bpy.data.objects[MAIN].active_material.node_tree.nodes:
        raise ValueError('Contaminated control')
    study=plan['setup']
    for key,(view,*bounds) in study['sites'].items():
        with render.shot(view,4096,study['spp']) as s:
            device=scene.device()
            r=s.render
            r.use_persistent_data=True
            r.image_settings.file_format='PNG'
            r.image_settings.color_depth='16'
            r.image_settings.color_mode='RGB'
            border.border(s,bounds)
            c=s.cycles
            c.use_adaptive_sampling=c.use_animated_seed=False
            c.use_denoising=True
            c.denoiser='OPENIMAGEDENOISE'
            for n in study['seeds']:
                c.seed=n
                file=doc.with_name(f'{key}-{n}.png')
                log=file.with_suffix('.json')
                if log.exists() and file.exists() and read(log)['input']==digest(doc) and read(log)['sha']==digest(file):
                    continue
                begin=time.monotonic()
                temp=file.with_suffix('.partial.png')
                scene.render(temp)
                temp.replace(file)
                write(log,dict(input=digest(doc),sha=digest(file),exposure=n,engine=device,spp=c.samples,
                      time=time.monotonic()-begin,camera=s.camera.name,size=[r.resolution_x,r.resolution_y],
                      crop=bounds,path=file.relative_to(ROOT).as_posix()))


if __name__=='__main__':
    operation,plan=sys.argv[sys.argv.index('--')+1:]
    {'setup':setup,'capture':capture}[operation](Path(plan))
