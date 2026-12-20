"""Install calibrated native brow guides in a packed head with its original optics."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene,probe_relay,revision
from scripts.probe_facial_fibres import reader
from scripts.common import read,write,digest


def control(_spec):
    apply=reader('brows')
    return lambda row:dict(settings=row['params'],audit=apply(row['groom']))


def study(folder):
    spec=read(folder/'plan.json')
    r=bpy.context.scene.render
    if [r.resolution_x,r.resolution_y]!=spec['original']:
        raise ValueError('Changed brow camera')
    r.resolution_x,r.resolution_y=spec['resolution']
    probe_relay.study(folder,control)


def prepare(folder):
    src=Path(bpy.data.filepath).resolve().parent
    req=revision.request(src,folder)
    cfg=read(folder/'params.json')
    key=read(folder/'bench/decision.json')
    op=cfg['native']['brow_vectors']
    s=bpy.context.scene
    if (s['version']!=src.name or s.camera.name!='Camera • reference'
        or key['source']!=req['model'] or op['control']!=key['control']
        or cfg['inherited'][-1]!=read(src/'params.json')['native']
        or digest(folder/'bench/decision.json')!=op['decision']):
        raise ValueError('Missing matching measurements for brow edit')
    receipt=control(op)(op['control'])
    bpy.context.preferences.filepaths.save_version=0
    s.cycles.samples=int(cfg['quality'])
    s['version']=folder.name
    s['parent_capture']=src.name
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(folder/'portrait.blend')
    write(folder/'prepared.json',dict(input=req,sha=digest(folder/'portrait.blend'),
           operations=['brow_vectors'],statistics=receipt))


if __name__=='__main__':
    op,folder=sys.argv[sys.argv.index('--')+1:]
    {'prepare':prepare,'study':study}[op](Path(folder).resolve())
