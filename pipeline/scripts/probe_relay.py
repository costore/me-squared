"""Follow the same reflected camera rays as a frame tilts, with all lamp planes rigid."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts.common import CP,read,write,digest
from scripts.probe_standoff import edit_setup


def lights(config):
    system=config['optical_scene']['detailed']['window']
    panels={'Window bank • %02d'%i:r for i,r in enumerate(system['panels'])}
    for row in config.get('inherited',[])+[config.get('native',{})]:
        for j,v in enumerate(row.get('strips',{}).get('emitters',[])):
            panels['Optical slot • %02d'%j]=v
    found={}
    for o in bpy.data.objects:
        if not (o.get('measured_lens_reflection') and o.get('lighting_only')):
            continue
        if o.name not in panels or o.type!='MESH':
            raise ValueError('Unresolved reflected source '+o.name)
        data=panels[o.name]
        centre=np.array(data['location'])
        points=np.array([o.matrix_world@v.co for v in o.data.vertices])
        dist=np.linalg.norm(points-centre,axis=1)
        if dist.max()>.37 or o.parent is not None:
            raise ValueError('Reflection panel not in expected coordinates')
        emission=next(n for n in o.data.materials[0].node_tree.nodes if n.type=='EMISSION')
        found[o.name]=dict(location=centre,points=len(points),radius=dist.max(),
                    kind=data['interface'],eye=data['eye'],matrix=np.asarray(o.matrix_world),
                    material=o.data.materials[0].name,power=emission.inputs['Strength'].default_value)
    if not found or len(found)!=len(panels):
        raise ValueError('Missing registered incidence panels')
    return found


def measure(lab):
    from scripts.probe_glass import trace
    doc=lab/'plan.json'
    cfg=read(doc)
    src=Path(bpy.data.filepath).resolve()
    if cfg['model']!=digest(src):
        raise ValueError('Wrong incidence model')
    lamps=lights(read(src.parent/'params.json'))
    write(lab/'lamps.json',lamps)
    edit=edit_setup(cfg)
    record=[]
    for n,step in enumerate(cfg['steps']):
        folder=lab/f'{n:02d}'
        f=folder/'angles.json'
        if not f.exists():
            report=edit(step)
            trace(folder)
            write(f,dict(plan=digest(doc),step=step,geometry=report,trace=digest(folder/'trace.json')))
        info=read(f)
        if (info['plan']!=digest(doc) or info['step']!=step or info['trace']!=digest(folder/'trace.json') or
                digest(folder/'specular.npy')!=read(folder/'trace.json')['hash']):
            raise ValueError('Changed incidence trace')
        record.append(info)
    write(lab/'paths.json',dict(input=digest(doc),lights=digest(lab/'lamps.json'),paths=record))


def driver(cfg):
    from mathutils import Matrix
    go=edit_setup(cfg)
    original=lights(read(Path(bpy.data.filepath).resolve().parent/'params.json'))
    matrices={k:np.array(v['matrix']) for k,v in original.items()}
    def set_stand(trial):
        info=go(trial['step'])
        if 'room' in trial:
            socket=bpy.context.scene.world.node_tree.nodes['Room orientation'].inputs['Rotation']
            if not hasattr(set_stand,'start'):
                set_stand.start=np.array(socket.default_value)
            if not np.allclose(set_stand.start,trial['old_room'],atol=.00002):
                raise ValueError('Unexpected initial orientation of the capture room '+str(set_stand.start))
            socket.default_value=trial['room']
            info['room']=list(socket.default_value)
        if set(trial['panels'])!=set(matrices):
            raise ValueError('Missing panel')
        for k,m in trial['panels'].items():
            a=np.asarray(m)
            if not (np.allclose(a[-1],[0.,0.,0.,1.]) and
                   np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=.00001) and
                   np.linalg.det(a[:3,:3])>.9999 and np.linalg.norm(a[:3,3])<.035):
                raise ValueError('Unphysical panel movement')
            bpy.data.objects[k].matrix_world=Matrix(a@matrices[k])
        bpy.context.view_layer.update()
        drift=max(float(np.abs(np.asarray(bpy.data.objects[k].matrix_world)-np.asarray(m)@matrices[k]).max())
                   for k,m in trial['panels'].items())
        if drift>2.e-6:
            raise ValueError('Changed panel transform')
        info.update(rigid=len(matrices),round_trip=drift,settings=trial['params'])
        return info
    return set_stand


def study(lab,controller=driver):
    from scripts import scene
    doc=lab/'plan.json'
    spec=read(doc)
    s=bpy.context.scene
    r=s.render
    if (digest(bpy.data.filepath)!=spec['model'] or spec['resolution']!=[r.resolution_x,r.resolution_y]
             or r.resolution_percentage!=100 or s.camera.name!='Camera • reference'):
        raise ValueError('Invalid reflection calibration')
    device=scene.device()
    s.cycles.samples=spec['samples']
    s.cycles.seed=spec['seed']
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    r.image_settings.color_depth='16'
    r.use_persistent_data=True
    r.use_border=True
    r.use_crop_to_border=False
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=spec['border']
    operation=controller(spec)
    rows=[]
    for i,trial in enumerate(spec['trials']):
        file=lab/f'{i:03d}.png'
        info=file.with_suffix('.json')
        if not file.exists():
            rec=operation(trial)
            temp=file.with_suffix('.partial.png')
            scene.render(temp)
            write(info,dict(plan=digest(doc),number=i,device=device,sha=digest(temp),
                        geometry=rec,lens=s.camera.data.lens,position=[list(v) for v in s.camera.matrix_world]))
            temp.replace(file)
        row=read(info)
        if row['sha']!=digest(file) or row['plan']!=digest(doc) or row['geometry']['settings']!=trial['params']:
            raise ValueError('Missing proof of panel placement')
        rows.append(row)
        print('Emitter fit',i,trial['params'],device,flush=True)
    write(lab/'series.json',rows)


def prepare(dst,key='relay',controller=driver):
    from scripts import scene,revision
    from scripts.trace_reflection import index
    src=Path(bpy.data.filepath).resolve().parent
    req=revision.request(src,dst)
    cfg=read(dst/'params.json')
    settings=cfg['native'][key]
    s=bpy.context.scene
    if (s['version']!=src.name or cfg['inherited'][-1]!=read(src/'params.json')['native']
           or s.camera.name!='Camera • reference' or settings['guides']!=digest(dst/'optics.npz')):
        raise ValueError('Inconsistent calibration or frame')
    audit=controller(settings)(settings['trial'])
    audit['contacts']={}
    for side in 'RL':
        arm=index(bpy.data.objects['Pad arm.'+side],True)
        audit['contacts'][side]=[len(arm.overlap(index(bpy.data.objects[k+'.'+side],True)))
                                 for k in ('Lens','Eyewire','Pad socket','Inner bevel')]
    bpy.context.preferences.filepaths.save_version=0
    s['version']=dst.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=req,sha=digest(dst/'portrait.blend'),
                 operations=[key],statistics=audit))


if __name__=='__main__':
    op,place=sys.argv[sys.argv.index('--')+1:]
    {'measure':measure,'study':study,'prepare':prepare}[op](Path(place).resolve())
