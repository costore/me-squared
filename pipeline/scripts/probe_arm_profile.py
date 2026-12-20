"""Rebuild the fitted stock, then adjust only the free span of the actual temples."""
import hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import bpy
from scripts import scene,revision,arm_profile,probe_endpiece,probe_relay
from scripts.probe_mount import world_mesh,index
from scripts.common import digest,read,write


def adjust(opt):
    roll=probe_endpiece.setup()
    guide=opt['from_stock']
    source=opt['geometry']
    arms={}
    def apply(trial):
        profile=trial['params']
        if not profile:
            if arms:
                raise ValueError('Unmodified exposure is only available before fitting')
            return dict(settings=[],states={})
        graph=bpy.context.evaluated_depsgraph_get()
        if not arms:
            if roll(guide)!=source:
                raise ValueError('The fixed control differs from the measured specimen')
            for side in 'RL':
                obj=bpy.data.objects['Temple.'+side]
                v,tri=world_mesh(obj,graph)
                arms[side]=(obj,v.reshape(90,14,3),tri)
        if profile==['stock']:
            return dict(settings=profile,states=source['states'])
        proof={}
        for side,(obj,before,tri) in arms.items():
            v=arm_profile.shape(before,side,profile)
            identity=probe_endpiece.assign(obj.data,v)
            gel=obj.data.materials[0]
            if not gel.name.startswith('Endpiece • arm'):
                raise ValueError('Uncalibrated temple coating')
            f=profile[-1]
            finish={'Base Color':[.009,.0077,.0076,1.],'Metallic':.47+.43*f,
                    'Roughness':.304+.265*f,'Coat Weight':.083-.069*f,
                    'Coat Roughness':.201+.16*f,'Specular IOR Level':.425-.175*f}
            probe_endpiece.set_values(gel,finish)
            bpy.context.view_layer.update()
            actual,faces=world_mesh(obj,graph)
            ends=np.r_[:4,84:90]
            if not np.array_equal(actual.reshape(before.shape)[ends],before[ends]):
                raise ValueError('Fixed terminal moved')
            rod=index(actual,faces)
            meet={}
            for key in ('Pivot pin','Earpiece','Hinge','Lens'):
                target=bpy.data.objects[key+'.'+side]
                meet[key]=len(rod.overlap(index(*world_mesh(target,graph))))
            if not all(meet[k] for k in ('Pivot pin','Earpiece','Hinge')) or meet['Lens']:
                raise ValueError('Separated arm, broken solder or hit lens')
            proof[side]=dict(coordinates=identity,fixed=hashlib.sha256(before[ends].tobytes()).hexdigest(),
                    surfaces=meet,peak_mm=float(np.linalg.norm(actual.reshape(before.shape)-before,axis=2).max()),
                    source=source['states'][side]['coordinates']['Temple'],material=finish)
        s=bpy.context.scene
        return dict(settings=profile,states=proof,gamma=s.view_settings.gamma,exposure=s.view_settings.exposure)
    return apply


def study(folder):
    spec=read(folder/'plan.json')
    r=bpy.context.scene.render
    if [r.resolution_x,r.resolution_y]!=spec['original']:
        raise ValueError('Wrong base still')
    r.resolution_x,r.resolution_y=spec['resolution']
    probe_relay.study(folder,controller=adjust)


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
        raise ValueError('Unverified endpiece sweep')
    operation=adjust(proof['initial'])(edit['control'])
    if operation!=proof['geometry']:
        raise ValueError('Mounted and measured arms differ')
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
