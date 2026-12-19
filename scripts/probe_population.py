"""Measure variable-count Curves proposals without modifying the source .blend."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts.common import read,write,digest
from scripts import scene
from scripts.build_hair import fibre
from scripts.filament import color


def replace(obj,archive,region,style):
    p,r=archive['p'],archive['r']
    curves=bpy.data.hair_curves.new(obj.name)
    curves.add_curves([p.shape[1]]*len(p))
    curves.set_types(type='CATMULL_ROM')
    curves.attributes['position'].data.foreach_set('vector',np.ascontiguousarray(
        scene.world(p),dtype='f').ravel())
    curves.attributes.new('radius','FLOAT','POINT').data.foreach_set(
        'value',np.ascontiguousarray(r*.001,dtype='f').ravel())
    curves.materials.append(fibre(region,style['brightness'],
                       dict(model=style['model'],specular={region:style['specular']})))
    obj.data=curves
    color(obj,archive['pigment'],style)
    obj.data.update_tag()
    bpy.context.view_layer.update()


def measure(folder):
    path=folder/'schedule.json'
    data=read(path)
    if digest(bpy.data.filepath)!=data['scene']:
        raise ValueError('Mismatched portrait')
    device=scene.device()
    s=bpy.context.scene
    s.cycles.samples=data['samples']
    s.cycles.use_adaptive_sampling=False
    s.cycles.seed=data['seed']
    s.render.use_persistent_data=True
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.image_settings.color_depth='16'
    w,h=data['wh']
    a,b,c,d=data['box']
    s.render.border_min_x=max(0.,(a-12.)/w)
    s.render.border_max_x=min(1.,(c+12.)/w)
    s.render.border_min_y=max(0.,1.-(d+12.)/h)
    s.render.border_max_y=min(1.,1.-(b-12.)/h)
    key=data['region']
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')==key)
    hashes=[]
    for spec in data['steps']:
        i=spec['index']
        target=folder/('%02d.png'%i)
        proof=target.with_suffix('.json')
        if not (target.is_file() and proof.is_file() and digest(target)==read(proof)['sha']
                       and digest(path)==read(proof)['schedule']):
            if i:
                cache=target.with_suffix('.npz')
                if digest(cache)!=spec['sha']:
                    raise ValueError('Edited fitting proposal')
                with np.load(cache) as arch:
                    replace(obj,arch,key,spec['style'])
            tmp=target.with_suffix('.partial.png')
            scene.render(tmp)
            tmp.replace(target)
            write(proof,dict(sha=digest(target),device=device,schedule=digest(path)))
        hashes.append(digest(target))
        print('Measured',key,i,flush=True)
    write(folder/'complete.json',dict(hash=digest(path),hashes=hashes))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
