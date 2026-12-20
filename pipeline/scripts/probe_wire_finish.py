"""Fit the two contiguous rings without painting geometry or modifying the optical stack."""
from pathlib import Path
import hashlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import revision,scene,wire_finish as finish
from scripts.common import read,write,digest

TANGENT='Polishing tangent'
FIELDS={'alpha':'Roughness','weight':'Coat Weight','coat':'Coat Roughness',
        'aniso':'Anisotropic','angle':'Anisotropic Rotation'}


def parts(prefix,n):
    objects=[bpy.data.objects[prefix+suffix] for suffix in 'RL']
    material=objects[0].data.materials[0]
    for ob in objects:
        if (ob.data.materials[0]!=material or len(ob.data.vertices)!=160*n
            or ob.data.attributes.get(TANGENT) or ob.data.users!=1):
            raise ValueError('Unexpected polishing target '+ob.name)
    return objects,material


def basis(ob,n):
    xyz=np.empty((160,n,3),'f')
    ob.data.vertices.foreach_get('co',xyz.ravel())
    v=finish.brush(xyz)
    att=ob.data.attributes.new(TANGENT,'FLOAT_VECTOR','POINT')
    att.data.foreach_set('vector',np.ascontiguousarray(v).ravel())
    ob.data.update()
    actual=np.empty_like(xyz)
    att.data.foreach_get('vector',actual.ravel())
    if not np.allclose(actual,v,atol=1.e-6):
        raise ValueError('Broken polishing direction')
    return hashlib.sha256(xyz.tobytes()).hexdigest()


def metal(source):
    copy=source.copy()
    copy.name=source.name+' • rim only'
    tree=copy.node_tree
    shader=tree.nodes['Principled BSDF']
    controls=shader.inputs
    if any(controls[k].is_linked for k in [*FIELDS.values(),'Base Color','Tangent']):
        raise ValueError('Existing procedural layers on the selected alloy')
    data={k:controls[key].default_value for k,key in FIELDS.items()}
    data['rgb']=list(controls['Base Color'].default_value)[:3]
    if data['aniso']!=0. or data['angle']!=0.:
        raise ValueError('The baseline metal already has an anisotropic response')
    flow=tree.nodes.new('ShaderNodeAttribute')
    flow.attribute_name=TANGENT
    flow.location=(-570,-340)
    transform=tree.nodes.new('ShaderNodeVectorTransform')
    transform.vector_type='VECTOR'
    transform.convert_from='OBJECT'
    transform.convert_to='WORLD'
    transform.location=(-354,-340)
    tree.links.new(flow.outputs['Vector'],transform.inputs[0])
    tree.links.new(transform.outputs[0],controls['Tangent'])
    return copy,controls,data


def controller(spec):
    controls=[]
    initial=[]
    shapes={}
    for prefix,n in [('Eyewire.',20),('Inner bevel.',13)]:
        objects,base=parts(prefix,n)
        alloy,sockets,row=metal(base)
        for ob in objects:
            shapes[ob.name]=basis(ob,n)
            ob.data.materials[0]=alloy
        controls.append(sockets)
        initial.append(row)
    def edit(trial):
        values=finish.material(initial,trial['params'])
        for slots,row in zip(controls,values,strict=True):
            slots['Base Color'].default_value=(*row['rgb'],1.)
            for k,key in FIELDS.items():
                slots[key].default_value=row[k]
        bpy.context.view_layer.update()
        return dict(settings=trial['params'],finish=values,initial=initial,geometry=shapes)
    return edit


def prepare(dst,key='wire_finish'):
    src=Path(bpy.data.filepath).resolve().parent
    req=revision.request(src,dst)
    cfg=read(dst/'params.json')
    s=bpy.context.scene
    if (s['version']!=src.name or cfg['inherited'][-1]!=read(src/'params.json')['native']
          or s.camera.name!='Camera • reference'):
        raise ValueError('Unexpected wire parent or view')
    data=cfg['native'][key]
    record=controller(data)(data['trial'])
    if record!=data['expected']:
        raise ValueError('Mismatched frame, alloy, or calibrated finish')
    bpy.context.preferences.filepaths.save_version=0
    s['version']=dst.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=req,sha=digest(dst/'portrait.blend'),
                 operations=[key],statistics=record))


if __name__=='__main__':
    from scripts import probe_relay
    op,where=sys.argv[sys.argv.index('--')+1:]
    lab=Path(where).resolve()
    if op=='prepare':
        prepare(lab)
    elif op=='study':
        plan=read(lab/'plan.json')
        if 'native' in plan:
            from scripts.pigment_delta import resized
            r=bpy.context.scene.render
            original=[r.resolution_x,r.resolution_y]
            if (original!=plan['native'] or
                  resized(plan['native_box'],original,plan['resolution'])!=plan['box']):
                raise ValueError('Proof lost the original frame')
            r.resolution_x,r.resolution_y=plan['resolution']
        probe_relay.study(lab,controller)
    else:
        raise ValueError('Unknown operation')
