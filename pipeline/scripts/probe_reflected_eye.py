"""Identify stray light around the inner limbus using paired optical exclusions in memory."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import read
from scripts.probe_relay import study


def control(spec):
    objects=bpy.context.scene.objects
    cases=dict(no_source=[o for o in objects if o.get('measured_lens_reflection')],
               no_glasses=[bpy.data.collections['05 • Spectacles']],
               no_duct=[o for o in objects if o.name.startswith('Medial canthus.')],
               no_lash=[o for o in objects if o.type=='CURVES' and o.get('region')=='lashes'],
               no_layer=[o for o in objects if o.name.startswith('Tear line.')])
    if any(not x for x in cases.values()):
        raise ValueError('Missing ocular comparison group '+str({k:len(v) for k,v in cases.items()}))
    elements=[obj for group in cases.values() for obj in group]
    hidden=[o.hide_render for o in elements]
    ar=bpy.data.materials['AR • optical polymer'].node_tree.nodes['AR reflectance'].inputs[1]
    terms=[ar]
    if ar.is_linked:
        layers=ar.links[0].from_node
        if layers.type!='MAP_RANGE':
            raise ValueError('Unknown lens coating')
        terms=[layers.inputs['To Min'],layers.inputs['To Max']]
    old=[v.default_value for v in terms]
    def set_case(trial):
        for obj,state in zip(elements,hidden):
            obj.hide_render=state
        name=trial['params'][0]
        for v,original in zip(terms,old):
            v.default_value=0. if name=='anti_reflection' else original
        for obj in cases.get(name,[]):
            obj.hide_render=True
        bpy.context.view_layer.update()
        return dict(settings=trial['params'],excluded=[o.name for o in cases.get(name,[])],ar=[v.default_value for v in terms])
    return set_case


if __name__=='__main__':
    folder=Path(sys.argv[sys.argv.index('--')+1]).resolve()
    plan=read(folder/'plan.json')
    r=bpy.context.scene.render
    if [r.resolution_x,r.resolution_y]!=plan['native']:
        raise ValueError('Changed diagnostic camera')
    r.resolution_x,r.resolution_y=plan['resolution']
    study(folder,control)
