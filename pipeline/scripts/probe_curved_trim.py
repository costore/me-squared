"""Apply just the previously confirmed trim section to a copy of the original portrait."""
from pathlib import Path
import sys,bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import revision,scene,curved_trim
from scripts.probe_bevel_curve import controller
from scripts.common import read,write,digest


def prepare(target):
    source=Path(bpy.data.filepath).resolve().parent
    req=revision.request(source,target)
    cfg=read(target/'params.json')
    s=bpy.context.scene
    if (s['version']!=source.name or cfg['inherited'][-1]!=read(source/'params.json')['native']
            or s.camera.name!='Camera • reference' or list(cfg['native'])!=['curved_trim']):
        raise ValueError('Unexpected trim source or history')
    selected=cfg['native']['curved_trim']
    observed=controller({})(selected['trial'])
    peak=curved_trim.check(observed,selected['expected'])
    for sign in 'RL':
        obj=bpy.data.objects['Inner bevel.'+sign]
        obj['fit_max_mm']=peak
        obj['description']='Estimated section curvature from registered light response. Inferred, not measured in 3D.'
    bpy.context.preferences.filepaths.save_version=0
    s['version']=target.name
    s['parent_capture']=source.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(target/'portrait.blend')
    write(target/'prepared.json',dict(input=req,sha=digest(target/'portrait.blend'),
            operations=['curved_trim'],statistics=observed))


if __name__=='__main__':
    action,path=sys.argv[sys.argv.index('--')+1:]
    if action!='prepare':
        raise ValueError('Unknown operation')
    prepare(Path(path).resolve())
