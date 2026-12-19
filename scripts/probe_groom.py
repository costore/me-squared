"""Rebuild one Curves material and change physical shafts in a disposable Blender process."""
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene
from scripts.build_hair import fibre
from scripts.filament import color
from scripts.common import read,write,digest


def measure(folder):
    path=folder/'request.json'
    data=read(path)
    if digest(bpy.data.filepath)!=data['sha']:
        raise ValueError('Stale portrait geometry')
    device=scene.device()
    s=bpy.context.scene
    s.cycles.samples=data['cfg']['probe_samples']
    s.cycles.use_adaptive_sampling=False
    s.cycles.seed=data['cfg']['seed']
    s.render.use_persistent_data=True
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.image_settings.color_depth='16'
    w,h=data['wh']
    a,b,c,d=data['box']
    s.render.border_min_x=max(0.,(a-16.)/w)
    s.render.border_max_x=min(1.,(c+16.)/w)
    s.render.border_min_y=max(0.,1.-(d+16.)/h)
    s.render.border_max_y=min(1.,1.-(b-16.)/h)
    key=data['region']
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')==key)
    hashes=[]
    for row in data['steps']:
        i=row['index']
        target=folder/('%02d.png'%i)
        if not target.exists():
            if i:
                file=target.with_suffix('.npz')
                if digest(file)!=row['probes_sha']:
                    raise ValueError('Curves were modified during calibration')
                with np.load(file) as f:
                    for attr,k,v in [('position','vector',scene.world(f['p'])),('radius','value',f['r']*.001)]:
                        obj.data.attributes[attr].data.foreach_set(k,np.ascontiguousarray(v,'f').ravel())
                    if 'Filament pigment' in obj.data.attributes:
                        obj.data.attributes.remove(obj.data.attributes['Filament pigment'])
                    style=row['style']
                    mat=fibre(key,style['brightness'],dict(model='HUANG',specular={key:style['specular']}))
                    obj.data.materials[0]=mat
                    color(obj,f['pigment'],dict(**style,pigment=data['cfg'][key]['pigment']))
                obj.data.update_tag()
                bpy.context.view_layer.update()
            tmp=target.with_suffix('.partial.png')
            scene.render(tmp)
            tmp.replace(target)
        hashes.append(digest(target))
        print('Cuticle exposure',key,i,flush=True)
    write(folder/'status.json',dict(sha=digest(path),hashes=hashes,device=device))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
