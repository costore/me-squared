"""Inspect skin exits on the evaluated sculpt and install verified native eyelash curves."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene,revision
from scripts.common import CP,read,write,digest


def reader():
    from scripts.trace_reflection import MAIN,index
    from scripts.probe_shadow import combine
    from scripts.probe_cilia import contacts
    data=bpy.data.objects['Eyelashes'].data
    count=len(data.curves)
    fields=(('position','vector',3),('radius','value',1))
    def arrays():
        coords=[]
        for key,axis,n in fields:
            a=data.attributes[key].data
            x=np.empty(len(a)*n,'f')
            a.foreach_get(axis,x)
            coords.append(x.reshape(count,-1,n))
        return coords
    p0,r0=arrays()
    skin=index(bpy.data.objects[MAIN],True)
    globes=combine([o for o in bpy.data.objects if o.name.startswith(('Lens.','Cornea.','Sclera.','Medial canthus.'))])
    tears=combine([o for o in bpy.data.objects if o.name.startswith('Tear line.')])
    def apply(trial):
        source=CP/trial['file']
        if digest(source)!=trial['sha']:
            raise ValueError('Stale eyelash geometry')
        with np.load(source) as z:
            p=scene.world(z['p']).astype('f')
            r=z['r'][:,:,None]*.001
        if (p0.shape!=p.shape or r0.shape!=r.shape or not np.isfinite(p).all() or not
             (r.min()>0 and r.max()<.000063)):
            raise ValueError('Eyelash shape/scale mismatch')
        n=p.shape[1] if trial['index']==0 else 3
        e=np.max(abs(p[:,:n]-p0[:,:n]))
        if e>2.e-7 or np.max(abs(r[:,:n]-r0[:,:n]))>2.e-9:
            raise ValueError('Eyelash registration differs')
        audit=contacts(p,skin,globes,tears,trial['wet_limit'])
        for (key,axis,_),x in zip(fields,[p,r],strict=True):
            data.attributes[key].data.foreach_set(axis,np.ascontiguousarray(x,'f').ravel())
        data.update_tag()
        bpy.context.view_layer.update()
        if not all(np.array_equal(a,b) for a,b in zip((p,r),arrays(),strict=True)):
            raise ValueError('Eyelash Blender round trip failed')
        return dict(**audit,root_error_mm=e*1000.,sha=trial['sha'])
    return apply


def study(lab):
    plan=lab/'plan.json'
    cfg=read(plan)
    if cfg['model']!=digest(bpy.data.filepath):
        raise ValueError('Expected the calibrated Blender source')
    s=bpy.context.scene
    r=s.render
    if cfg['resolution']!=[r.resolution_x,r.resolution_y] or r.resolution_percentage!=100:
        raise ValueError('Mismatched eyelash exposure')
    record=[]
    dev=scene.device()
    s.cycles.samples=cfg['samples']
    s.cycles.seed=cfg['seed']
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    r.use_persistent_data=True
    r.image_settings.color_depth='16'
    r.use_border=True
    r.use_crop_to_border=False
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=cfg['border']
    edit=reader()
    for i,trial in enumerate(cfg['trials']):
        path=lab/f'{i:03d}.png'
        stats=path.with_suffix('.json')
        if not path.is_file():
            info=edit(trial)
            temp=path.with_suffix('.partial.png')
            scene.render(temp)
            write(stats,dict(plan=digest(plan),number=i,device=dev,sha=digest(temp),
                  geometry=info,lens=s.camera.data.lens,position=[list(v) for v in s.camera.matrix_world]))
            temp.replace(path)
        row=read(stats)
        if row['plan']!=digest(plan) or row['sha']!=digest(path) or row['geometry']['sha']!=trial['sha']:
            raise ValueError('Unverified lash control')
        record.append(row)
        print('Eyelashes',i,dev,row['geometry'],flush=True)
    write(lab/'series.json',record)


def prepare(dst):
    src=Path(bpy.data.filepath).resolve().parent
    req=revision.request(src,dst)
    cfg=read(dst/'params.json')
    s=bpy.context.scene
    if (s['version']!=src.name or cfg['inherited'][-1]!=read(src/'params.json')['native']
            or s.camera.name!='Camera • reference'):
        raise ValueError('Reference scene changed')
    trial=cfg['native']['lash_arc']
    data=reader()(trial)
    if data['collision']:
        raise ValueError('Lashes intersect eye or frame')
    with np.load(CP/trial['file']) as z,np.load(CP/cfg['hair_variant']/'lashes.npz') as copy:
        if not (np.array_equal(z['p'],copy['positions']) and np.array_equal(z['r'],copy['radii'])):
            raise ValueError('Reopened lash arrays differ')
    bpy.context.preferences.filepaths.save_version=0
    s.cycles.samples=int(cfg['quality'])
    s['version']=dst.name
    s['parent_capture']=src.name
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=req,sha=digest(dst/'portrait.blend'),
                                   operations=['lash_arc'],statistics=data))


if __name__=='__main__':
    op,path=sys.argv[sys.argv.index('--')+1:]
    {'study':study,'prepare':prepare}[op](Path(path).resolve())
