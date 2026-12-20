"""Isolate wet tissue and outer sclera by switches and measure direct visibility rays."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from mathutils import Vector
import numpy as np
from scripts.common import read,write,digest
from scripts.probe_neutral import POSE,MAIN
from scripts import scene
from scripts.plates import border
from scripts.render import shot
from scripts.trace_reflection import index


def trace(folder,s,sites):
    name=['Sclera.R','Cornea.R','Tear line.R','Tear line.film.R',MAIN,'Medial canthus.R']
    surfaces=[(key,index(bpy.data.objects[key],True)) for key in name
                 if bpy.data.objects.get(key) and not bpy.data.objects[key].hide_render]
    cam=s.camera
    p=cam.matrix_world.translation
    rect=np.array(cam.data.view_frame(scene=s))
    lower=rect.min(0)
    size=rect.max(0)-lower
    output=[]
    for u,v in sites:
        q=lower+size*np.array([(u+.5)/s.render.resolution_x,1.-(v+.5)/s.render.resolution_y,0.])
        ray=(cam.matrix_world@Vector(q)-p).normalized()
        records=[]
        for key,tree in surfaces:
            hit,n,face,t=tree.ray_cast(p,ray)
            if hit is not None:
                records.append(dict(name=key,mm=t*1000.,face=face,incidence=-ray.dot(n)))
        output.append(dict(uv=[u,v],stack=sorted(records,key=lambda r:r['mm'])))
    write(folder/'rays.json',output)


def run(folder):
    folder.mkdir(parents=True,exist_ok=True)
    raw=digest(bpy.data.filepath)
    test=read(folder/'spec.json')
    if test['model']!=raw:
        raise ValueError('Wrong source')
    key=bpy.data.objects[MAIN].data.shape_keys.key_blocks[POSE]
    key.value=test['pose']
    bpy.context.view_layer.update()
    with shot('bare_face',test['size'],test['samples']) as s:
        r=s.render
        x1,y1,x2,y2=border(r.resolution_x,r.resolution_y,test['box'])
        s.cycles.seed=test['seed']
        s.cycles.use_adaptive_sampling=False
        s.cycles.use_animated_seed=False
        r.image_settings.color_depth='16'
        r.image_settings.color_mode='RGB'
        r.use_persistent_data=True
        people={k:bpy.data.objects[k] for k in ['Sclera.R','Tear line.R','Tear line.film.R']}
        states={k:bool(obj.hide_render) for k,obj in people.items()}
        trace(folder,s,test['sample'])
        r.use_border=True
        r.use_crop_to_border=True
        r.border_min_x,r.border_min_y=0.,0.
        r.border_max_x,r.border_max_y=x2,y2
        r.border_min_x,r.border_min_y=x1,y1
        shader=next(n for n in people['Sclera.R'].data.materials[0].node_tree.nodes if n.type=='BSDF_PRINCIPLED')
        channels=['Specular IOR Level','Coat Weight']
        defaults={k:shader.inputs[k].default_value for k in channels}
        for spec in test['tests']:
            tag,disable,matte=spec
            path=folder/(tag+'.png')
            if path.is_file():
                continue
            for k,v in people.items():
                v.hide_render=states[k] or k in disable
            for k,v in defaults.items():
                if shader.inputs[k].is_linked:
                    raise ValueError('Unexpected scleral modulation')
                shader.inputs[k].default_value=0. if matte else v
            bpy.context.view_layer.update()
            tmp=path.with_suffix('.partial.png')
            scene.render(tmp)
            write(path.with_suffix('.json'),dict(settings=spec,device=s.cycles.device,
                   plan=digest(folder/'spec.json'),sha=digest(tmp),original=states))
            tmp.replace(path)
    print('CORNER',folder)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
