"""Transfer the qualified relief and grooms to both expression endpoints."""
from pathlib import Path
import sys
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene,revision
from scripts.common import read,write,digest
from scripts.build_skin_material import MAIN
from scripts.cheek_silhouette import install


def prepare(dst):
    parent=Path(bpy.data.filepath).resolve().parent
    req=revision.request(parent,dst)
    s=bpy.context.scene
    cfg=read(dst/'params.json')
    spec=cfg['native']['chin_variant']
    source=dst/'depth/decision.json'
    if (s['version']!=parent.name or s.camera.name!='Camera • reference' or
            spec['parent']!=parent.name or digest(source)!=spec['decision'] or
            not read(source)['ok'] or read(source)['source']!=req['model'] or
            read(source)['vector_mm']!=spec['coefficient']):
        raise ValueError('Chin registration no longer belongs to the source scene')
    head=bpy.data.objects[MAIN]
    prior=head.get('lateral_fit')
    install(dst,spec)
    if prior is None:
        del head['lateral_fit']
    else:
        head['lateral_fit']=prior
    (dst/'lateral.json').replace(dst/'chin_geometry.json')
    head['chin_relief']='Camera-ray constrained estimate from calibrated light response. No profile photograph.'
    bpy.context.preferences.filepaths.save_version=0
    s.cycles.samples=int(cfg['quality'])
    s['version']=dst.name
    s['parent_capture']=parent.name
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=req,sha=digest(dst/'portrait.blend'),
            operations=['chin_variant'],audit=digest(dst/'chin_geometry.json')))


if __name__=='__main__':
    op,folder=sys.argv[sys.argv.index('--')+1:]
    if op!='prepare':
        raise ValueError('Unknown operation')
    prepare(Path(folder).resolve())
