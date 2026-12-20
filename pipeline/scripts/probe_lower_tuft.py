"""Save and inspect both accepted and rejected experimental guides without editing the parent."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import revision,scene
from scripts.labial_light import install
from scripts.common import CP,read,write,digest
from scripts.probe_facial_fibres import reader
from scripts.tuft_handoff import matches


def apply(dst,key):
    parent=Path(bpy.data.filepath).resolve().parent
    task=revision.request(parent,dst)
    cfg=read(dst/'params.json')
    spec=cfg['native'][key]
    s=bpy.context.scene
    path=dst/'bench/decision.json'
    record=read(path)
    if (s['version']!=parent.name or s.camera.name!='Camera • reference'
            or cfg['inherited'][-1]!=read(parent/'params.json')['native']
            or not matches(record,spec,task['model'],digest(path))):
        raise ValueError('Different camera, parent or unverified beard treatment')
    hair=spec['groom']
    style=cfg['optical_scene']['filament']['beard']
    with np.load(CP/hair['file']) as z,np.load(CP/cfg['hair_variant']/'beard.npz') as groom:
        if (digest(CP/style['file'])!=style['sha'] or not np.array_equal(np.load(CP/style['file']),z['c'])
            or not np.array_equal(groom['positions'],z['p']) or not np.array_equal(groom['radii'],z['r'])):
            raise ValueError('Guide files differ from the optical measurement')
    audit=reader('beard')(hair)
    if digest(dst/'albedo.png')!=spec['channels']['albedo']['sha']:
        raise ValueError('Missing undercoat')
    if 'relight' in spec:
        report=dst/'bench/relight.json'
        if digest(report)!=spec['relight'] or read(report)['source']!=digest(path):
            raise ValueError('Unregistered illumination check')
    if key!='lower_tuft':
        install(dst,spec)
    elif digest(dst/'albedo.png')!=digest(parent/'albedo.png'):
        raise ValueError('Guide-only treatment changed the skin')
    bpy.context.preferences.filepaths.save_version=0
    s['version']=dst.name
    s['parent_capture']=parent.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=task,sha=digest(dst/'portrait.blend'),
            operations=[key],statistics=audit,albedo=digest(dst/'albedo.png')))


def entry(key):
    op,folder=sys.argv[sys.argv.index('--')+1:]
    if op!='prepare':
        raise ValueError('Unknown handoff')
    apply(Path(folder).resolve(),key)


if __name__=='__main__':
    entry('lower_tuft')
