"""Bracket the absorption and geometry of the beard without changing lighting."""
from pathlib import Path
import bpy
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene
from scripts.common import read,write,digest


def sweep(folder):
    plan=folder/'request.json'
    job=read(plan)
    if digest(bpy.data.filepath)!=job['scene']:
        raise ValueError('Measurement scene does not match')
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='beard')
    s=bpy.context.scene
    device=scene.device()
    s.cycles.seed=job['seed']
    s.cycles.samples=job['samples']
    s.cycles.use_adaptive_sampling=False
    r=s.render
    r.use_border=True
    r.use_crop_to_border=False
    r.use_persistent_data=True
    r.image_settings.color_depth='16'
    w,h=job['wh']
    a,b,c,d=job['box']
    r.border_min_x=max(.0,a/w)
    r.border_max_x=min(1.,c/w)
    r.border_min_y=max(.0,1.-d/h)
    r.border_max_y=min(1.,1.-b/h)
    records=[]
    for i,row in enumerate(job['steps']):
        source=folder/f'{i:02d}.npz'
        if row['data']!=digest(source):
            raise ValueError('Different test fibres')
        target=source.with_suffix('.png')
        proof=source.with_suffix('.json')
        if not target.exists():
            with np.load(source) as f:
                for attribute,kind,value in [('position','vector',scene.world(f['p'])),
                   ('radius','value',.001*f['r']),('Filament pigment','value',f['c'])]:
                    obj.data.attributes[attribute].data.foreach_set(kind,np.ascontiguousarray(value,'f').ravel())
                obj.data.update_tag()
                bpy.context.view_layer.update()
            tmp=target.with_suffix('.partial.png')
            scene.render(tmp)
            write(proof,dict(request=digest(plan),image=digest(tmp),index=i,device=device))
            tmp.replace(target)
        meta=read(proof)
        if meta['request']!=digest(plan) or meta['image']!=digest(target) or meta['index']!=i:
            raise ValueError('Inconsistent measurement '+str(target))
        print('Strand response',i,device,flush=True)
        records.append(meta)
    write(folder/'done.json',dict(plan=digest(plan),records=records))


if __name__=='__main__':
    sweep(Path(sys.argv[sys.argv.index('--')+1]))
