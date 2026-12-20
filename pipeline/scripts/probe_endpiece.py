"""Install and render calibrated metal endpieces with original camera and lighting."""
from pathlib import Path
import sys,hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene,revision,endpiece as ep
from scripts.common import read,write,digest
from scripts.probe_mount import world_mesh,index


def rings(m,n):
    for row in range(m-1):
        for i in range(n):
            a=row*n+i
            b=row*n+(i+1)%n
            yield (b,b+n,a+n,a)
    yield tuple(reversed(range(n)))
    yield tuple(range((m-1)*n,m*n))


def mesh_edit(name,coords):
    """The ends are planar. Four smaller rings form the radiused terminal edge."""
    m,n,_=coords.shape
    geom=bpy.data.meshes.new(name)
    geom.from_pydata(scene.world(coords.reshape(-1,3)).tolist(),[],list(rings(m,n)))
    geom.update()
    if geom.validate(verbose=False):
        raise ValueError('Endpiece mesh required repair')
    for i,f in enumerate(geom.polygons):
        if len(f.vertices)==4:
            f.use_smooth=True
    return geom


def set_values(mat,values):
    bsdf=mat.node_tree.nodes['Principled BSDF']
    for k,v in values.items():
        if bsdf.inputs[k].is_linked:
            raise ValueError('Existing optical drive')
        bsdf.inputs[k].default_value=v


def coating(colour,matte):
    warm=np.array([.027,.014,.009])
    dark=np.array([.013,.0085,.0078])
    metal=dark*(1.-colour)+colour*warm
    return dict(
        plate={'Base Color':[*metal,1.],'Metallic':.78-.37*colour,'Roughness':.105+.146*matte,
               'Coat Weight':.32-.19*matte,'Coat Roughness':.055+.08*matte},
        barrel={'Base Color':[*(.63*metal),1.],'Metallic':.45,'Roughness':.242+.132*matte,
                'Coat Weight':.14,'Coat Roughness':.26},
        arm={'Base Color':[.012,.0093,.0085,1.],'Metallic':.27,'Roughness':.21+.16*matte,
             'Coat Weight':.14,'Coat Roughness':.203+.073*matte})


def assign(geom,pos):
    x=np.ascontiguousarray(scene.world(pos.reshape(-1,3)),'f').ravel()
    if len(geom.vertices)*3!=len(x):
        raise ValueError('Wrong number of vertices')
    geom.vertices.foreach_set('co',x)
    geom.update()
    y=np.empty_like(x)
    geom.vertices.foreach_get('co',y)
    if not np.array_equal(x,y):
        raise ValueError('Could not place metal parts')
    return hashlib.sha256(y.tobytes()).hexdigest()


def setup():
    src={}
    graph=bpy.context.evaluated_depsgraph_get()
    for side in 'RL':
        objects={}
        parts={}
        for key,name,count in [('Hinge','Hinge',18),('Temple','Temple',14),('Pin','Pivot pin',14)]:
            ob=bpy.data.objects[name+'.'+side]
            if (ob.data.users!=1 or len(ob.modifiers) or len(ob.data.materials)!=1 or
                not np.array_equal(np.asarray(ob.matrix_world),np.eye(4))):
                raise ValueError('Missing rigid single-user optical part')
            objects[key]=ob
            parts[key]=world_mesh(ob,graph)[0].reshape(-1,count,3)
        src[side]=(objects,parts)
    nose=bpy.data.objects['Bridge']
    if not np.array_equal(np.asarray(nose.matrix_world),np.eye(4)):
        raise ValueError('Non-rigid bridge installation')
    bar0=world_mesh(nose,graph)[0].reshape(40,18,3)
    materials={}
    changes={}
    def apply(trial):
        p=trial['params']
        if not p:
            if changes:
                raise ValueError('Control must precede optical variants')
            return dict(settings=p,states={})
        nose_hash=assign(nose.data,ep.bridge(bar0))
        settings=coating(*p[-2:])
        for key,values in settings.items():
            if key not in materials:
                mat=src['R'][0]['Hinge'].data.materials[0].copy()
                mat.name='Endpiece • '+key
                materials[key]=mat
            set_values(materials[key],values)
        proof={}
        for side,(objects,parts) in src.items():
            mod=ep.transform(parts,side,p)
            if side not in changes:
                geom=mesh_edit('Swept joint.'+side,mod['Hinge'])
                geom.materials.append(materials['plate'])
                geom.materials.append(materials['barrel'])
                # Assign indices after creating the slots.
                n=mod['Hinge'].shape[1]
                end=len(geom.polygons)-2
                for i,f in enumerate(geom.polygons):
                    f.material_index=int(i//n>=15 and i!=end)
                old=objects['Hinge'].data
                objects['Hinge'].data=geom
                if old.users==0:
                    bpy.data.meshes.remove(old)
                objects['Pin'].data.materials[0]=materials['barrel']
                objects['Temple'].data.materials[0]=materials['arm']
                changes[side]=geom
            hashes={key:assign(objects[key].data,pos) for key,pos in mod.items()}
            bpy.context.view_layer.update()
            geo={key:world_mesh(ob,graph) for key,ob in objects.items()}
            bar=index(*geo['Hinge'])
            # Recheck mechanical attachments by actual triangle intersection.
            contacts={'Pivot sleeve':len(index(*geo['Pin']).overlap(index(*geo['Temple'])))}
            nose_meets={}
            for key in ('Eyewire','Temple','Pin','Inner bevel','Lens'):
                other=geo[key] if key in geo else world_mesh(bpy.data.objects[key+'.'+side],graph)
                bvh=index(*other)
                contacts[key]=len(bar.overlap(bvh))
                if key in ('Eyewire','Inner bevel','Lens'):
                    nose_meets[key]=len(index(*world_mesh(nose,graph)).overlap(bvh))
            if (not ep.connected(contacts) or not nose_meets['Eyewire']
                  or nose_meets['Lens'] or nose_meets['Inner bevel']):
                raise ValueError('Joint clearance '+side+repr((contacts,nose_meets)))
            hashes['Bridge']=nose_hash
            proof[side]=dict(coordinates=hashes,contacts=contacts,bridge=nose_meets,
                peak_temple_mm=float(np.linalg.norm(mod['Temple']-parts['Temple'],axis=2).max()),
                terminal_fixed=bool(np.array_equal(mod['Temple'][69:],parts['Temple'][69:])),
                faces=len(geo['Hinge'][1]))
        return dict(settings=p,states=proof,coating=settings)
    return apply


def study(folder):
    doc=folder/'plan.json'
    spec=read(doc)
    s=bpy.context.scene
    r=s.render
    if (digest(bpy.data.filepath)!=spec['model'] or [r.resolution_x,r.resolution_y]!=spec['original']
        or r.resolution_percentage!=100 or s.camera.name!='Camera • reference'):
        raise ValueError('Camera or model changed')
    device=scene.device()
    r.resolution_x,r.resolution_y=w,h=spec['resolution']
    s.cycles.samples=spec['samples']
    s.cycles.seed=spec['seed']
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    r.use_persistent_data=True
    r.image_settings.color_depth='16'
    r.use_border=True
    r.use_crop_to_border=False
    x,y,u,v=spec['box']
    if not (0<=x<u<=w and 0<=y<v<=h):
        raise ValueError('Invalid frame coverage')
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=x/w,u/w,1.-v/h,1.-y/h
    adjust=setup()
    records=[]
    for i,trial in enumerate(spec['trials']):
        image=folder/f'{i:03d}.png'
        receipt=image.with_suffix('.json')
        if not image.exists():
            rec=adjust(trial)
            temp=image.with_suffix('.partial.png')
            scene.render(temp)
            write(receipt,dict(plan=digest(doc),number=i,sha=digest(temp),device=device,
                geometry=rec,box=spec['box'],lens=s.camera.data.lens,view=s.camera.name,
                gamma=s.view_settings.gamma,exposure=s.view_settings.exposure,
                position=[list(v) for v in s.camera.matrix_world]))
            temp.replace(image)
        row=read(receipt)
        if (row['plan']!=digest(doc) or row['sha']!=digest(image)
              or row['geometry']['settings']!=trial['params']):
            raise ValueError('Changed exposure')
        records.append(row)
        print('Endpiece',i,trial['params'],device,flush=True)
    write(folder/'series.json',records)


def prepare(folder):
    src=Path(bpy.data.filepath).resolve().parent
    req=revision.request(src,folder)
    s=bpy.context.scene
    cfg=read(folder/'params.json')
    edit=cfg['native']['endpiece']
    doc=folder/'bench/decision.json'
    proof=read(doc)
    if (s['version']!=src.name or cfg['inherited'][-1]!=read(src/'params.json')['native']
         or req['model']!=proof['source'] or digest(doc)!=edit['decision']
         or proof['control']!=edit['control'] or s.camera.name!='Camera • reference'):
        raise ValueError('Unverified endpiece')
    operation=setup()(edit['control'])
    if operation!=proof['geometry']:
        raise ValueError('Measured and applied hardware differ')
    s['version']=folder.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.preferences.filepaths.save_version=0
    scene.save(folder/'portrait.blend')
    write(folder/'prepared.json',dict(input=req,sha=digest(folder/'portrait.blend'),
                   operations=['endpiece'],statistics=operation))


if __name__=='__main__':
    step,site=sys.argv[sys.argv.index('--')+1:]
    {'study':study,'prepare':prepare}[step](Path(site).resolve())
