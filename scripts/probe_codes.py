"""Measure native Cycles filament response under an unchanged environment and viewpoint."""
from pathlib import Path
import sys
import numpy as np
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest
from scripts import scene


def run(folder):
    study=folder/'codes.json'
    spec=read(study)
    expected=digest(study)
    source=folder/'patterns.npy'
    if digest(bpy.data.filepath)!=spec['portrait'] or digest(source)!=spec['patterns']:
        raise ValueError('Changed portrait or codes')
    device=scene.device()
    s=bpy.context.scene
    s.cycles.seed=spec['seed']
    s.cycles.samples=spec['samples']
    s.cycles.use_adaptive_sampling=False
    s.render.use_persistent_data=True
    s.render.image_settings.color_depth='16'
    s.render.use_border=True
    s.render.use_crop_to_border=False
    a,b,c,d=spec['box']
    w,h=spec['wh']
    s.render.border_min_x=max(0.,(a-18.)/w)
    s.render.border_min_y=max(0.,1.-(d+18.)/h)
    s.render.border_max_x=min(1.,(c+18.)/w)
    s.render.border_max_y=min(1.,1.-(b-18.)/h)
    shape=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')==spec['region']).data
    attr=shape.attributes['Filament pigment']
    patterns=np.load(source)
    old=np.empty(len(attr.data),'f')
    attr.data.foreach_get('value',old)
    if not np.allclose(old,patterns[0],atol=1.e-6) or not np.all((patterns>=0.)&(patterns<=1.)):
        raise ValueError('Per-fibre channel does not match source')
    rows=[]
    for i,values in enumerate(patterns):
        file=folder/('%03d.png'%i)
        log=file.with_suffix('.json')
        key=dict(spec=expected,index=i)
        if not(file.exists() and log.exists() and read(log)==dict(**key,sha=digest(file))):
            attr.data.foreach_set('value',np.ascontiguousarray(values,'f'))
            shape.update_tag()
            bpy.context.view_layer.update()
            tmp=file.with_suffix('.partial.png')
            scene.render(tmp)
            tmp.replace(file)
            write(log,dict(**key,sha=digest(file)))
        rows.append(read(log))
        print('Material probe',i,len(patterns),flush=True)
    write(folder/'status.json',dict(spec=expected,rows=rows,device=device))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
