"""Install only the exact Curves and albedo measured under all light conditions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene,revision
from scripts.common import CP,read,write,digest
from scripts.labial_light import install
from scripts.probe_facial_fibres import reader
from scripts.build_skin_material import MAIN


def prepare(dst):
    parent=Path(bpy.data.filepath).resolve().parent
    req=revision.request(parent,dst)
    s=bpy.context.scene
    cfg=read(dst/'params.json')
    spec=cfg['native']['root_pigment']
    decision=dst/'bench/decision.json'
    lights=dst/'bench/relight.json'
    control=read(decision)['control']
    if (s['version']!=parent.name or s.camera.name!='Camera • reference'
           or cfg['inherited'][-1]!=read(parent/'params.json')['native']
           or spec['decision']!=digest(decision) or spec['relight']!=digest(lights)
           or read(lights)['source']!=spec['decision'] or not read(lights)['passed']
           or not read(decision)['qualified'] or req['model']!=read(decision)['source']
           or any(spec[k]!=control[k] for k in ['groom','channels'])):
        raise ValueError('Unverified material or wrong source portrait')
    test=spec['groom']
    with np.load(CP/test['file']) as arr:
        tone=cfg['optical_scene']['filament']['beard']
        if (digest(CP/tone['file'])!=tone['sha'] or not np.array_equal(np.load(CP/tone['file']),arr['c'])):
            raise ValueError('Groom pigmentation not registered')
    audit=reader('beard')(test)
    install(dst,spec)
    head=bpy.data.objects[MAIN]
    head['sublabial_pigment']='Estimated reflectance on visible hair-bearing skin. Sparse root region only.'
    bpy.context.preferences.filepaths.save_version=0
    s.cycles.samples=int(cfg['quality'])
    s['version']=dst.name
    s['parent_capture']=parent.name
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=req,sha=digest(dst/'portrait.blend'),
            operations=['root_pigment'],statistics=audit,albedo=digest(dst/'albedo.png')))


if __name__=='__main__':
    op,path=sys.argv[sys.argv.index('--')+1:]
    if op!='prepare':
        raise ValueError('Unknown material operation')
    prepare(Path(path).resolve())
