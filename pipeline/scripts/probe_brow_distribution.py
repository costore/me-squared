"""Measure and apply brow calibre and microfacet parameters. Read back the actual sockets."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene,revision,probe_relay,fibre_optics,probe_brow_vectors
from scripts.common import read,write,digest


def control(spec):
    update=probe_brow_vectors.control(spec)
    def apply(row):
        proof=update(row)
        request=dict(parts=dict(brows=row['finish']))
        fibre_optics.shafts(request)
        _,pairs=fibre_optics.derive(request)
        if not pairs or any(abs(socket.default_value-goal)>1.e-6 for socket,goal in pairs):
            raise ValueError('Unconfirmed strand reflectance')
        bpy.context.view_layer.update()
        proof.update(finish=row['finish'])
        return proof
    return apply


def study(folder):
    plan=read(folder/'plan.json')
    r=bpy.context.scene.render
    if [r.resolution_x,r.resolution_y]!=plan['original']:
        raise ValueError('Unexpected camera')
    r.resolution_x,r.resolution_y=plan['resolution']
    probe_relay.study(folder,control)


def prepare(folder):
    src=Path(bpy.data.filepath).resolve().parent
    req=revision.request(src,folder)
    cfg=read(folder/'params.json')
    decision=read(folder/'bench/decision.json')
    op=cfg['native']['brow_distribution']
    s=bpy.context.scene
    if (s['version']!=src.name or s.camera.name!='Camera • reference'
         or decision['source']!=req['model'] or op['control']!=decision['control']
         or cfg['inherited'][-1]!=read(src/'params.json')['native']
         or op['control']['finish']!=cfg['optical_scene']['detailed']['optics']['shafts']['parts']['brows']
         or digest(folder/'bench/decision.json')!=op['decision']):
        raise ValueError('Optical measurements are inconsistent')
    proof=control(op)(op['control'])
    bpy.context.preferences.filepaths.save_version=0
    s.cycles.samples=int(cfg['quality'])
    s['version']=folder.name
    s['parent_capture']=src.name
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(folder/'portrait.blend')
    write(folder/'prepared.json',dict(input=req,sha=digest(folder/'portrait.blend'),
          operations=['brow_distribution'],statistics=proof))


if __name__=='__main__':
    op,path=sys.argv[sys.argv.index('--')+1:]
    {'study':study,'prepare':prepare}[op](Path(path).resolve())
