"""Keep the existing 3D curve controls. Add a distance-dependent keratin/epithelial junction."""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from scripts import scene,probe_iris_flash as bank,lash_sleeve as model
from scripts.common import ROOT,read,write,digest


def coords(data):
    path=ROOT/data['geometry']
    fiber=bpy.data.objects['Eyelashes']
    n=len(fiber.data.curves)
    a=fiber.data.attributes
    if fiber.type!='CURVES' or digest(path)!=data['sha'] or n!=data['count']:
        raise ValueError('Different curves')
    with np.load(path) as z:
        xyz=np.empty_like(z['p'],'f')
        a['position'].data.foreach_get('vector',xyz.ravel())
        if np.max(abs(xyz*1000.-z['p']))>.00008:
            raise ValueError('Shaft moved')
        distance=model.distances(z['arc'],z['contact'],z['cosine'],xyz.shape[1],data['values'][2])
        if np.any(distance[:,0]>=0) or np.any(distance[:,-1]<=data['values'][0]):
            raise ValueError('Displaced eyelash')
    return np.ascontiguousarray(distance,'f').ravel()


def install(data):
    h=bpy.data.objects['Eyelashes']
    attr=data['field']
    if attr in h.data.attributes:
        raise ValueError('Duplicate keratin field')
    field=h.data.attributes.new(name=attr,domain='POINT',type='FLOAT')
    field.data.foreach_set('value',coords(data))
    tree=h.active_material.node_tree
    t=tree.nodes
    final=next(a for a in t if a.type=='OUTPUT_MATERIAL' and a.is_active_output)
    shader=final.inputs['Surface'].links[0].from_socket
    if 'Follicle • warmth' not in t or shader.node.bl_idname!='ShaderNodeBsdfHairPrincipled':
        raise ValueError('Prior keratin treatment is required')
    width,weight,power,thin,tone=data['values']
    x,y=final.location[:]
    link=tree.links.new
    def new(typ,name,dx,dy):
        a=t.new('ShaderNode'+typ)
        a.label=a.name='Lid • '+name
        a.location=(x+dx,y+dy)
        a.width=196
        return a
    final.location.x+=915
    source=new('Attribute','Exit distance',-24,-895)
    source.attribute_name=field.name
    ramp=new('MapRange','Root blend (mm)',246,-706)
    ramp.interpolation_type='SMOOTHSTEP'
    ramp.clamp=True
    for k,v in zip(('From Min','From Max','To Min','To Max'),(0.,width,weight,0.)):
        ramp.inputs[k].default_value=v
    link(source.outputs['Fac'],ramp.inputs['Value'])
    scatter=new('BsdfDiffuse','Perifollicular tissue',-45,-1275)
    scatter.inputs['Color'].default_value=(.128+tone,.059+tone*.49,.030+tone*.31,1.)
    scatter.inputs['Roughness'].default_value=.5
    thinfilm=new('BsdfTransparent','Clear layer',-46,-1539)
    thinfilm.inputs['Color'].default_value=(.987,.967,.948,1.)
    local=new('MixShader','Partial coverage',262,-1280)
    local.inputs[0].default_value=thin
    link(scatter.outputs[0],local.inputs[1])
    link(thinfilm.outputs[0],local.inputs[2])
    join=new('MixShader','Emergence',602,-103)
    link(ramp.outputs[0],join.inputs[0])
    link(shader,join.inputs[1])
    link(local.outputs[0],join.inputs[2])
    link(join.outputs[0],final.inputs['Surface'])
    h.data.update_tag()
    bpy.context.view_layer.update()
    return inspect(data)


def inspect(data):
    h=bpy.data.objects['Eyelashes']
    width,weight,exponent,thin,tone=data['values']
    v=h.data.attributes[data['field']]
    t=h.active_material.node_tree.nodes
    field=np.empty(len(v.data),'f')
    v.data.foreach_get('value',field)
    ramp=t['Lid • Root blend (mm)']
    if (v.domain!='POINT' or v.data_type!='FLOAT' or not np.array_equal(field,coords(data))
        or t['Lid • Exit distance'].attribute_name!=v.name or not t['Lid • Emergence'].outputs[0].is_linked
        or not ramp.outputs[0].is_linked or not ramp.inputs[0].is_linked or
        not np.allclose([ramp.inputs['From Max'].default_value,ramp.inputs['To Min'].default_value,
           t['Lid • Partial coverage'].inputs[0].default_value],[width,weight,thin])):
        raise ValueError('Altered emergence field')
    return dict(count=len(h.data.curves),field=v.name,minimum=float(field.min()),maximum=float(field.max()),
        signature=hashlib.sha256(field.tobytes()).hexdigest(),profile=bpy.context.scene.cycles_curves.shape)


def run(mode,doc):
    req=read(doc)
    plan=read(doc.with_name('design.json') if mode=='edit' else doc.parent.parent/'design.json')
    if (digest(__file__)!=plan['worker'] or digest(model.__file__)!=plan['formula']
        or digest(bpy.data.filepath)!=req['input'] or bpy.data.libraries or
        any(im.source=='FILE' and not im.packed_file for im in bpy.data.images)):
        raise ValueError('Wrong scene')
    if mode=='edit':
        report=install(plan['field'])
        bpy.context.preferences.filepaths.save_version=0
        dest=doc.with_name('portrait.blend')
        scene.save(dest,pack=False)
        bpy.ops.wm.open_mainfile(filepath=str(dest),load_ui=False,use_scripts=False)
        bpy.context.view_layer.update()
        if inspect(plan['field'])!=report:
            raise ValueError('Material changed')
        write(doc.with_name('saved.json'),dict(input=digest(doc),sha=digest(dest),report=report))
        return
    source=read(doc.parent.parent/'saved.json')
    if req['input']!=source['sha'] or inspect(plan['field'])!=source['report']:
        raise ValueError('Unregistered eyelashes')
    cfg=req['sensor']
    s=bpy.context.scene
    cam=s.camera
    if cam.name!='Portrait • eye' or not cam.data.dof.use_dof or list(map(list,cam.matrix_world))!=plan['pose']:
        raise ValueError('Different sensor')
    s.render.resolution_x=cfg['width']
    s.render.resolution_y=round(.65*cfg['width'])
    bank.border(s,cfg['crop'])
    c=s.cycles
    c.samples=cfg['samples']
    c.use_adaptive_sampling=c.use_animated_seed=False
    c.use_denoising=True
    c.denoiser='OPENIMAGEDENOISE'
    c.seed=cfg['seed']
    device=scene.device()
    temp=doc.with_name('pending.png')
    scene.render(temp)
    plate=doc.with_name('eye.png')
    temp.replace(plate)
    write(doc.with_name('receipt.json'),dict(input=digest(doc),image=digest(plate),engine=device,seed=c.seed,spp=c.samples))


if __name__=='__main__':
    action,file=sys.argv[sys.argv.index('--')+1:]
    run(action,Path(file))
