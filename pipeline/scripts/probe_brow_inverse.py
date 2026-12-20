"""Persist calibrated diameters on existing native eyebrow splines. Freeze other attributes."""
from pathlib import Path
import hashlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene,revision
from scripts.common import digest,write,read,CP


def prepare(folder,key='brow_inverse'):
    src=Path(bpy.data.filepath).resolve().parent
    task=revision.request(src,folder)
    cfg=read(folder/'params.json')
    spec=cfg['native'][key]
    decision=folder/'bench/decision.json'
    info=read(decision)
    s=bpy.context.scene
    if (s['version']!=src.name or s.camera.name!='Camera • reference'
          or cfg['inherited'][-1]!=read(src/'params.json')['native']
          or spec['decision']!=digest(decision) or spec['control']!=info['control']
          or info['source']!=task['model']):
        raise ValueError('Optical measurements do not describe this source')
    item=info['control']['groom']
    path=CP/item['file']
    if digest(path)!=item['sha'] or item['key']!='brows':
        raise ValueError('Fitted eyebrow controls changed')
    with np.load(path) as doc:
        p,c,r=doc['p'],doc['c'],doc['r']
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='brows')
    data=obj.data
    def sample(key,prop,n):
        layer=data.attributes[key].data
        v=np.empty(len(layer)*n,'f')
        layer.foreach_get(prop,v)
        return v
    def lock():
        points=sample('position','vector',3)
        pigment=sample('Filament pigment','value',1)
        if (not np.allclose(points,scene.world(p).ravel(),atol=2.e-7,rtol=0.)
             or not np.array_equal(pigment,c)):
            raise ValueError('Movement or changed scattering in an anchored shaft')
        return hashlib.sha256(points.tobytes()+pigment.tobytes()).hexdigest()
    frozen=lock()
    measured=np.ascontiguousarray(r.ravel()*.001,'f')
    if len(c)!=len(data.curves) or r.min()<=0. or r.max()>.0805:
        raise ValueError('Invalid curve count or radius')
    data.attributes['radius'].data.foreach_set('value',measured)
    data.update_tag()
    bpy.context.view_layer.update()
    if not np.array_equal(sample('radius','value',1),measured) or lock()!=frozen:
        raise ValueError('Unexpected attribute after installing the measured width')
    bpy.context.preferences.filepaths.save_version=0
    s['version']=folder.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(folder/'portrait.blend')
    write(folder/'prepared.json',dict(input=task,sha=digest(folder/'portrait.blend'),
        operations=[key],statistics=dict(control=item['sha'],calibre=hashlib.sha256(
        measured.tobytes()).hexdigest(),fixed=frozen,n=len(c),samples=int(r.size))))


if __name__=='__main__':
    op,path=sys.argv[sys.argv.index('--')+1:]
    {'prepare':prepare}[op](Path(path).resolve())
