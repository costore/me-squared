"""Ablate and measure the outline of real scalp Curves, keeping shaders and camera fixed."""
from pathlib import Path
import sys
import bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest
from scripts import scene


def render(folder):
    task=folder/'survey.json'
    job=read(task)
    if digest(bpy.data.filepath)!=job['scene']:
        raise ValueError('Different scalp specimen')
    device=scene.device()
    s=bpy.context.scene
    s.cycles.samples=job['samples']
    s.cycles.seed=job['seed']
    s.cycles.use_adaptive_sampling=False
    r=s.render
    r.use_border=True
    r.use_crop_to_border=False
    r.use_persistent_data=True
    r.image_settings.color_depth='16'
    a,b,c,d=job['box']
    w,h=job['wh']
    r.border_min_x=max(0.,(a-12.)/w)
    r.border_max_x=min(1.,(c+12.)/w)
    r.border_min_y=max(0.,1.-(d+12.)/h)
    r.border_max_y=min(1.,1.-(b-12.)/h)
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='scalp')
    hashes=[]
    for row in job['steps']:
        i=row['index']
        path=folder/('%02d.npz'%i)
        if digest(path)!=row['sha']:
            raise ValueError('Scalp curves or reflectance changed')
        target=path.with_suffix('.png')
        if not target.exists():
            if i:
                with np.load(path) as q:
                    for key,kind,values in [('position','vector',scene.world(q['p'])),('radius','value',q['r']*.001),
                               ('Filament pigment','value',q['c'])]:
                        obj.data.attributes[key].data.foreach_set(kind,np.ascontiguousarray(values,'f').ravel())
                obj.data.update_tag()
                bpy.context.view_layer.update()
            tmp=target.with_suffix('.partial.png')
            scene.render(tmp)
            tmp.replace(target)
        hashes.append(digest(target))
        print('Scalp measurement',i,flush=True)
    write(folder/'observed.json',dict(plan=digest(task),device=device,sha=hashes))


if __name__=='__main__':
    render(Path(sys.argv[sys.argv.index('--')+1]))
