"""Run the arm-geometry study with independently controlled reflectance."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import arm_profile as ap,probe_arm_profile as rod,probe_endpiece,probe_relay,revision,scene
from scripts.common import read,write,digest


def control(spec):
    alter=rod.adjust(spec)
    def apply(trial):
        state=alter(trial)
        p=trial['params']
        if not p or p==['stock']:
            return state
        coating=ap.finish(p[-1])
        for side,v in state['states'].items():
            arm=bpy.data.objects['Temple.'+side]
            mat=arm.data.materials[0]
            probe_endpiece.set_values(mat,coating)
            v['material']=coating
        bpy.context.view_layer.update()
        return state
    return apply


def study(folder):
    spec=read(folder/'plan.json')
    r=bpy.context.scene.render
    if [r.resolution_x,r.resolution_y]!=spec['original'] or spec['satin']!=ap.SATIN:
        raise ValueError('Wrong base image or finish')
    r.resolution_x,r.resolution_y=spec['resolution']
    probe_relay.study(folder,controller=control)


def prepare(folder):
    src=Path(bpy.data.filepath).resolve().parent
    req=revision.request(src,folder)
    s=bpy.context.scene
    cfg=read(folder/'params.json')
    edit=cfg['native']['arm_profile']
    doc=folder/'bench/decision.json'
    proof=read(doc)
    if (s['version']!=src.name or cfg['inherited'][-1]!=read(src/'params.json')['native']
         or req['model']!=proof['source'] or digest(doc)!=edit['decision']
         or proof['control']!=edit['control'] or s.camera.name!='Camera • reference'):
        raise ValueError('Unverified arm correction')
    operation=control(proof['initial'])(edit['control'])
    if operation!=proof['geometry']:
        raise ValueError('Arm surfaces changed after release')
    s['version']=folder.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.preferences.filepaths.save_version=0
    scene.save(folder/'portrait.blend')
    write(folder/'prepared.json',dict(input=req,sha=digest(folder/'portrait.blend'),
                       operations=['arm_profile'],statistics=operation))


if __name__=='__main__':
    step,site=sys.argv[sys.argv.index('--')+1:]
    {'study':study,'prepare':prepare}[step](Path(site).resolve())
