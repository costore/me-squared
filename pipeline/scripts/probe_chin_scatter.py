"""Use existing physical beard material. Change only the tested per-curve scattering weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import probe_relay,revision,scene
from scripts.common import CP,read,write,digest


def load(record):
    path=CP/record['file']
    if digest(path)!=record['sha']:
        raise ValueError('Changed chin scattering mask')
    weights=np.load(path)
    if weights.dtype!=np.float32 or not ((weights>=0)&(weights<=1)).all():
        raise ValueError('Unexpected material values')
    return weights


def controller(spec):
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='beard')
    data=obj.data
    layer=data.attributes['Pale shaft influence']
    n=len(data.curves)
    def fetch():
        v=np.empty(n,'f')
        layer.data.foreach_get('value',v)
        return v
    initial=fetch()
    if layer.domain!='CURVE' or not np.array_equal(load(spec['initial']),initial):
        raise ValueError('An earlier treatment would have been overwritten')
    nodes=data.materials[0].node_tree.nodes
    if (not nodes.get('Local pale shafts')
         or nodes['Pale shaft influence'].attribute_name!=layer.name
         or not nodes['Local pale shafts'].outputs[0].is_linked):
        raise ValueError('Secondary hair material is missing')
    def update(row):
        change=load(row['weights'])
        if change.shape!=initial.shape or not np.array_equal(change[initial>0.],initial[initial>0.]):
            raise ValueError('Attempt to alter an earlier light strand')
        layer.data.foreach_set('value',change)
        data.update_tag()
        bpy.context.view_layer.update()
        got=fetch()
        if not np.array_equal(got,change):
            raise ValueError('Unconfirmed hair material attribute')
        return dict(settings=row['params'],influence=row['weights']['sha'],n=n,
                    updated=int(np.sum(change!=initial)),existing=int(np.sum(initial>0)))
    return update


def study(folder):
    spec=read(folder/'plan.json')
    render=bpy.context.scene.render
    if [render.resolution_x,render.resolution_y]!=spec['original']:
        raise ValueError('Changed reference resolution')
    render.resolution_x,render.resolution_y=spec['resolution']
    probe_relay.study(folder,controller)


def prepare(dst):
    src=Path(bpy.data.filepath).resolve().parent
    task=revision.request(src,dst)
    cfg=read(dst/'params.json')
    spec=cfg['native']['chin_scatter']
    s=bpy.context.scene
    decision=dst/'bench/decision.json'
    info=read(decision)
    if (s['version']!=src.name or s.camera.name!='Camera • reference'
          or cfg['inherited'][-1]!=read(src/'params.json')['native']
          or spec['measurements']!=digest(decision) or spec['chosen']!=info['control']
          or spec['initial']!=info['initial'] or info['source']!=task['model']):
        raise ValueError('Changed source exposure')
    proof=controller(spec)(spec['chosen'])
    if proof['updated']<=0 or proof['updated']!=spec['chosen']['active']:
        raise ValueError('Missing local scattering edit')
    bpy.context.preferences.filepaths.save_version=0
    s['version']=dst.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=task,sha=digest(dst/'portrait.blend'),
                           operations=['chin_scatter'],statistics=proof))


if __name__=='__main__':
    op,path=sys.argv[sys.argv.index('--')+1:]
    {'study':study,'prepare':prepare}[op](Path(path).resolve())
