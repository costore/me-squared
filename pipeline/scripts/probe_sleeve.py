"""Mount measured endpieces while keeping every vertex on the original arms."""
from pathlib import Path
import sys,hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import probe_endpiece as base,probe_relay,revision,scene,sleeve
from scripts.common import read,write,digest
from scripts.probe_mount import world_mesh,index


def raw(obj):
    v=np.empty(3*len(obj.data.vertices),'f')
    obj.data.vertices.foreach_get('co',v)
    return v


def fingerprint(q):
    return hashlib.sha256(q.tobytes()).hexdigest()


def adjust(spec):
    operation=base.setup()
    old={}
    for k in 'RL':
        obj=bpy.data.objects['Temple.'+k]
        old[k]=(obj,raw(obj),obj.data.materials[0])
    def apply(trial):
        info=operation(trial)
        if not trial['params']:
            return info
        if info!=spec['stock']:
            raise ValueError('Unapproved part profile')
        graph=bpy.context.evaluated_depsgraph_get()
        for k,(obj,coords,mat) in old.items():
            obj.data.vertices.foreach_set('co',coords)
            obj.data.materials[0]=mat
            obj.data.update()
            bpy.context.view_layer.update()
            current=raw(obj)
            state=info['states'][k]
            state.update(original=fingerprint(coords),material=mat.name,
                         terminal_fixed=bool(np.array_equal(coords,current)),
                         peak_temple_mm=float(abs(current-coords).max()*1000.))
            state['coordinates']['Temple']=fingerprint(current)
            rod=index(*world_mesh(obj,graph))
            for name,slot in [('Hinge','Temple'),('Pivot pin','Pivot sleeve'),
                              ('Earpiece',None),('Lens',None)]:
                target=index(*world_mesh(bpy.data.objects[name+'.'+k],graph))
                number=len(rod.overlap(target))
                if (name=='Lens')!=bool(number==0):
                    raise ValueError('Lateral contact changed for '+name)
                if slot is not None:
                    state['contacts'][slot]=number
        info['coating'].pop('arm')
        if not sleeve.controls(info,spec['stock']):
            raise ValueError('Motion of a fixed arm')
        return info
    return apply


def study(folder):
    spec=read(folder/'plan.json')
    r=bpy.context.scene.render
    if [r.resolution_x,r.resolution_y]!=spec['original']:
        raise ValueError('Changed sensor')
    r.resolution_x,r.resolution_y=spec['resolution']
    probe_relay.study(folder,controller=adjust)


def prepare(folder):
    src=Path(bpy.data.filepath).resolve().parent
    req=revision.request(src,folder)
    s=bpy.context.scene
    cfg=read(folder/'params.json')
    spec=cfg['native']['sleeve']
    doc=folder/'bench/decision.json'
    info=read(doc)
    if (s['version']!=src.name or cfg['inherited'][-1]!=read(src/'params.json')['native']
         or info['source']!=req['model'] or digest(doc)!=spec['decision']
         or info['control']!=spec['control'] or s.camera.name!='Camera • reference'):
        raise ValueError('Missing independently measured endpiece')
    operation=adjust(info)(spec['control'])
    if operation!=info['geometry']:
        raise ValueError('Different optical components after mounting')
    s['version']=folder.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.preferences.filepaths.save_version=0
    scene.save(folder/'portrait.blend')
    write(folder/'prepared.json',dict(input=req,sha=digest(folder/'portrait.blend'),
                      operations=['sleeve'],statistics=operation))


if __name__=='__main__':
    mode,place=sys.argv[sys.argv.index('--')+1:]
    {'study':study,'prepare':prepare}[mode](Path(place).resolve())
