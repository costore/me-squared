"""Native Cycles measurements and installation for the same registered facial curves."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene,revision
from scripts.common import CP,read,write,digest


def reader(group):
    data=next(o.data for o in bpy.data.objects if o.type=='CURVES' and o.get('region')==group)
    count=len(data.curves)
    fields=(('position','vector',3),('radius','value',1),('Filament pigment','value',1))
    def arrays():
        result=[]
        for key,prop,n in fields:
            attr=data.attributes[key].data
            a=np.empty(len(attr)*n,'f')
            attr.foreach_get(prop,a)
            result.append(a)
        return result
    a,b,c=arrays()
    origin=a.reshape(count,-1,3)[:,0].copy()
    def edit(trial):
        f=CP/trial['file']
        if digest(f)!=trial['sha'] or trial['key']!=group:
            raise ValueError('Obsolete hair probe')
        with np.load(f) as z:
            p,r,h=z['p'],z['r'],z['c']
        t=scene.world(p).astype('f')
        e=float(np.max(abs(t[:,0]-origin)))
        if (t.shape!=(count,len(b)//count,3) or r.shape!=t.shape[:2] or h.shape!=c.shape or
                e>2.e-7 or r.min()<=0. or r.max()>.098 or h.min()<0. or h.max()>1.):
            raise ValueError('Hair contact or physical values changed')
        values=[t.ravel(),r.ravel()*.001,h]
        if not any(trial['info']['controls']) and any(not np.allclose(x,y,atol=2.e-7,rtol=1.e-6)
                                        for x,y in zip((a,b,c),values,strict=True)):
            raise ValueError('Initial grooming differs from the measured population')
        for (key,prop,_),v in zip(fields,values,strict=True):
            data.attributes[key].data.foreach_set(prop,np.ascontiguousarray(v,'f'))
        data.update_tag()
        bpy.context.view_layer.update()
        if not all(np.array_equal(x,y) for x,y in zip(arrays(),values,strict=True)):
            raise ValueError('Re-reading changed brow attributes')
        return dict(key=group,n=count,root_error_mm=e*1000.,sha=trial['sha'])
    return edit


def study(lab):
    plan=lab/'plan.json'
    cfg=read(plan)
    if cfg['model']!=digest(bpy.data.filepath):
        raise ValueError('Measurement requested for another Blender file')
    s=bpy.context.scene
    r=s.render
    if cfg['resolution']!=[r.resolution_x,r.resolution_y] or r.resolution_percentage!=100:
        raise ValueError('Mismatched facial exposure')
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
    edit=reader(cfg['key'])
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
            raise ValueError('Unverified brow control')
        record.append(row)
        print('Exposure',i,dev,flush=True)
    write(lab/'series.json',record)


def prepare(dst):
    source=Path(bpy.data.filepath).resolve().parent
    req=revision.request(source,dst)
    cfg=read(dst/'params.json')
    s=bpy.context.scene
    if (s['version']!=source.name or cfg['inherited'][-1]!=read(source/'params.json')['native']
            or s.camera.name!='Camera • reference'):
        raise ValueError('Parent differs from the fitted scene')
    trial=cfg['native']['facial_fibres']
    key=trial['key']
    data=reader(key)(trial)
    with np.load(CP/trial['file']) as z, np.load(CP/cfg['hair_variant']/(key+'.npz')) as copy:
        pigment=np.load(CP/cfg['optical_scene']['filament'][key]['file'])
        if not (np.array_equal(copy['positions'],z['p']) and np.array_equal(copy['radii'],z['r'])
                and np.array_equal(pigment,z['c'])):
            raise ValueError('Reopened hair arrays differ from the source treatment')
    bpy.context.preferences.filepaths.save_version=0
    s.cycles.samples=int(cfg['quality'])
    s['version']=dst.name
    s['parent_capture']=source.name
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=req,sha=digest(dst/'portrait.blend'),
                                   operations=['facial_fibres'],statistics=data))


if __name__=='__main__':
    op,path=sys.argv[sys.argv.index('--')+1:]
    {'study':study,'prepare':prepare}[op](Path(path).resolve())
