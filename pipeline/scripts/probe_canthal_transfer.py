"""Install the measured correction on another parent in Blender without re-fitting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.probe_fornix import setup
from scripts import revision,scene
from scripts.common import read,write,digest


def prepare(folder):
    src=Path(bpy.data.filepath).resolve().parent
    task=revision.request(src,folder)
    s=bpy.context.scene
    cfg=read(folder/'params.json')
    spec=cfg['native']['canthal_transfer']
    doc=folder/'bench/decision.json'
    info=read(doc)
    if (s['version']!=src.name or cfg['inherited'][-1]!=read(src/'params.json')['native']
         or info['source']!=task['model'] or digest(doc)!=spec['decision']
         or info['control']!=spec['control'] or s.camera.name!='Camera • reference'):
        raise ValueError('Mismatched measured medial transition')
    operation=setup()(spec['control'])
    if operation!=info['geometry']:
        raise ValueError('Changed conjunctival attachment')
    s['version']=folder.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.preferences.filepaths.save_version=0
    scene.save(folder/'portrait.blend')
    write(folder/'prepared.json',dict(input=task,sha=digest(folder/'portrait.blend'),
                      operations=['canthal_transfer'],statistics=operation))


if __name__=='__main__':
    op,f=sys.argv[sys.argv.index('--')+1:]
    {'prepare':prepare}[op](Path(f).resolve())
