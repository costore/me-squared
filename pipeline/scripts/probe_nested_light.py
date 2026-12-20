"""Change only physical sources contributing to specular paths in the reference scene."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts.common import ROOT,read,write,digest
from scripts import probe_emitter_balance as lamps,probe_relay as relay


def room():
    tree=bpy.context.scene.world.node_tree
    hdri=tree.nodes['Environment intensity'].inputs['Scale']
    floor=tree.nodes['Fill radiance'].inputs[1]
    if hdri.is_linked or floor.is_linked or floor.type!='VECTOR':
        raise ValueError('Unrecognized environment light')
    a,b=float(hdri.default_value),np.array(floor.default_value)
    if a<=0. or np.min(b)<=0.:
        raise ValueError('Missing two positive contributions')
    def change(light,base):
        hdri.default_value=a*light
        floor.default_value=b*base
        bpy.context.view_layer.update()
        return dict(raw=[a,b.tolist()],applied=[float(hdri.default_value),list(floor.default_value)])
    return change


def measure(path):
    data=read(path/'spec.json')
    stop=data['exclude']
    if stop not in ('environment','fill') or data['script']!=digest(__file__):
        raise ValueError('Misidentified contribution')
    proof=room()(float(stop!='environment'),float(stop!='fill'))
    write(path/'setup.json',proof)
    lamps.measure(path)


def control(spec):
    drive=room()
    optical=lamps.control(spec)
    config=read(ROOT/'configs/nested-light.json')
    def apply(trial):
        for i,values in enumerate([[trial['environment']],[trial['fill']],np.ravel(list(trial['power'].values()))]):
            a,b=config['bounds'][i]
            if not (np.min(values)>=a-1.e-5 and np.max(values)<=b+1.e-5):
                raise ValueError('Optical correction out of range')
        stats=optical(trial)
        stats['room']=drive(trial['environment'],trial['fill'])
        return stats
    return apply


def study(path):
    spec=read(path/'plan.json')
    r=bpy.context.scene.render
    if spec['native']!=[r.resolution_x,r.resolution_y]:
        raise ValueError('Wrong native size')
    r.resolution_x,r.resolution_y=spec['resolution']
    relay.study(path,control)


if __name__=='__main__':
    op,job=sys.argv[sys.argv.index('--')+1:]
    jobs={'measure':measure,'study':study,'prepare':lambda f:relay.prepare(f,'nested_light',control)}
    jobs[op](Path(job).resolve())
