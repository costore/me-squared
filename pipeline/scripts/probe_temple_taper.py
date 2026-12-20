"""Install the approved local guides on a copy and read every point and radius back."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from scripts import scene,revision,shaft_flow
from scripts.common import CP,read,write,digest


def prepare(dst,key='temple_taper'):
    src=Path(bpy.data.filepath).resolve().parent
    task=revision.request(src,dst)
    cfg=read(dst/'params.json')
    settings=cfg['native'][key]
    s=bpy.context.scene
    if (s['version']!=src.name or s.camera.name!='Camera • reference' or
          cfg['inherited'][-1]!=read(src/'params.json')['native'] or
          settings['expected']!=cfg['hair_variant']):
        raise ValueError('Inconsistent parent groom')
    proof=shaft_flow.control(settings['source'])(settings['mode'])
    hair=next(o.data for o in s.objects if o.type=='CURVES' and o.get('region')=='scalp')
    with np.load(CP/settings['expected']/'scalp.npz') as guide:
        point,radius=guide['positions'],guide['radii']
    pos=np.empty_like(point)
    rad=np.empty_like(radius)
    hair.attributes['position'].data.foreach_get('vector',pos.ravel())
    hair.attributes['radius'].data.foreach_get('value',rad.ravel())
    proof.update(position_m=float(np.max(np.abs(pos-scene.world(point)))),
                 radius_m=float(np.max(np.abs(rad-.001*radius))))
    if proof['position_m']>1.e-7 or proof['radius_m']>1.e-8:
        raise ValueError('Published hair differs from screened hair')
    bpy.context.preferences.filepaths.save_version=0
    s['version']=dst.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=task,sha=digest(dst/'portrait.blend'),
                                  operations=[key],statistics=proof))


def entry(key):
    op,folder=sys.argv[sys.argv.index('--')+1:]
    if op!='prepare':
        raise ValueError('Invalid scalp mode')
    prepare(Path(folder).resolve(),key)


if __name__=='__main__':
    entry('temple_taper')
