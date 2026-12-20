"""Render guide alternatives without changing shaders, lamps or curve counts."""
import sys
from pathlib import Path
import numpy as np
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest
from scripts import scene


def render(folder):
    task=folder/'request.json'
    request=read(task)
    if request['sha']!=digest(bpy.data.filepath):
        raise ValueError('Unmatched groom study')
    s=bpy.context.scene
    dev=scene.device()
    s.cycles.seed=request['cfg']['seed']
    s.cycles.samples=request['cfg']['probe_samples']
    s.cycles.use_adaptive_sampling=False
    s.render.use_persistent_data=True
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.image_settings.color_depth='16'
    a,b,c,d=request['box']
    w,h=request['wh']
    s.render.border_min_x=max(0.,(a-7.)/w)
    s.render.border_max_x=min(1.,(c+7.)/w)
    s.render.border_min_y=max(0.,1.-(d+7.)/h)
    s.render.border_max_y=min(1.,1.-(b-7.)/h)
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')==request['region'])
    hashes=[]
    for row in request['steps']:
        i=row['index']
        target=folder/('%02d.png'%i)
        if not target.exists():
            if i:
                path=target.with_suffix('.npz')
                if row['probes_sha']!=digest(path):
                    raise ValueError('Altered curve candidate')
                with np.load(path) as f:
                    for attr,k,v in [('position','vector',scene.world(f['p'])),('radius','value',f['r']*.001)]:
                        obj.data.attributes[attr].data.foreach_set(k,np.ascontiguousarray(v,'f').ravel())
                obj.data.update_tag()
                bpy.context.view_layer.update()
            tmp=target.with_suffix('.partial.png')
            scene.render(tmp)
            tmp.replace(target)
        hashes.append(digest(target))
        print('Guide bracket',i,flush=True)
    write(folder/'capture.json',dict(sha=digest(task),hashes=hashes,device=dev))


if __name__=='__main__':
    render(Path(sys.argv[sys.argv.index('--')+1]))
