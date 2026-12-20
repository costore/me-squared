"""Apply bounded scattering and audit all actual beard control points in Blender."""
from pathlib import Path
import hashlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import revision,scene
from scripts.common import read,write,digest
from scripts.probe_chin_scatter import controller


def physical():
    data=next(o.data for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='beard')
    points=np.empty((len(data.attributes['radius'].data),4),'f')
    for key,layer,n in [('position','vector',3),('radius','value',1)]:
        state=np.empty((len(points),n),'f')
        data.attributes[key].data.foreach_get(layer,state.ravel())
        points[:,slice(0,3) if n==3 else slice(3,4)]=state
    if not np.isfinite(points).all():
        raise ValueError('Missing points in a measured shaft')
    return dict(count=len(points),geometry=hashlib.sha256(points.tobytes()).hexdigest())


def prepare(dst):
    src=Path(bpy.data.filepath).resolve().parent
    task=revision.request(src,dst)
    cfg=read(dst/'params.json')
    s=bpy.context.scene
    spec=cfg['native']['chin_bands']
    doc=dst/'bench/decision.json'
    info=read(doc)
    if (s['version']!=src.name or s.camera.name!='Camera • reference'
          or cfg['inherited'][-1]!=read(src/'params.json')['native']
          or spec['measurements']!=digest(doc) or spec['chosen']!=info['control']
          or spec['initial']!=info['initial'] or info['source']!=task['model']):
        raise ValueError('Incorrect light response or parent')
    before=physical()
    confirmation=controller(spec)(spec['chosen'])
    if (confirmation['updated']<=0 or confirmation['updated']!=spec['chosen']['active']
            or before!=physical()):
        raise ValueError('Not a pure shader edit')
    s.cycles.samples=int(cfg['quality'])
    s['version']=dst.name
    s['parent_capture']=src.name
    s.render.filepath='//matched.png'
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=task,sha=digest(dst/'portrait.blend'),
          operations=['chin_bands'],statistics=confirmation,physical=before))


if __name__=='__main__':
    op,path=sys.argv[sys.argv.index('--')+1:]
    {'prepare':prepare}[op](Path(path).resolve())
