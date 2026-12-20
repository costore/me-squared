"""Install and read back the measured lobe, without adding or dropping a single root."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from scripts import revision,scene
from scripts.common import CP,read,write,digest
from scripts.probe_shaft_sheen import controller


def prepare(dst):
    source=Path(bpy.data.filepath).resolve().parent
    req=revision.request(source,dst)
    cfg=read(dst/'params.json')
    spec=cfg['native']['secondary_fibres']
    s=bpy.context.scene
    if (s['version']!=source.name or s.camera.name!='Camera • reference'
           or cfg['inherited'][-1]!=read(source/'params.json')['native']):
        raise ValueError('Wrong registered frame')
    trial=spec['trial']
    audit=controller(spec)(trial)
    if audit['effect']['assigned']!=trial['field']['active']:
        raise ValueError('Unregistered pale strand treatment')
    with (np.load(CP/trial['groom']['file']) as a,
          np.load(CP/cfg['hair_variant']/'beard.npz') as b):
        pigment=cfg['optical_scene']['filament']['beard']
        if (not np.array_equal(a['p'],b['positions']) or not np.array_equal(a['r'],b['radii'])
                or not np.array_equal(a['c'],np.load(CP/pigment['file']))
                or digest(CP/pigment['file'])!=pigment['sha']):
            raise ValueError('Stored guides differ from the calibrated treatment')
    bpy.context.preferences.filepaths.save_version=0
    s.cycles.samples=int(cfg['quality'])
    s['version']=dst.name
    s['parent_capture']=source.name
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=req,sha=digest(dst/'portrait.blend'),
             operations=['secondary_fibres'],statistics=audit))


if __name__=='__main__':
    op,folder=sys.argv[sys.argv.index('--')+1:]
    if op!='prepare':
        raise ValueError('Unknown fibre operation')
    prepare(Path(folder).resolve())
