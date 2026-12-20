"""Move a single scene-wide specular environment. Keep lens and eyeballs fixed."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts.common import read,write,digest
from scripts.probe_nested_light import control as power
from scripts import probe_emitter_balance as lamps,probe_relay as relay
from scripts.nested_turn import rotation


def pose():
    env=bpy.context.scene.world.node_tree.nodes['Room orientation'].inputs['Rotation']
    before=list(env.default_value)
    if env.is_linked:
        raise ValueError('Unexpected room transform driver')
    def set_pose(turn):
        angles=rotation(turn['original'],turn['offset'])
        if not np.allclose(before,turn['original'],atol=1.e-6) or angles!=turn['rotation']:
            raise ValueError('Unregistered room orientation')
        env.default_value=angles
        bpy.context.view_layer.update()
        return dict(requested=turn,applied=list(env.default_value))
    return set_pose


def measure(path):
    spec=read(path/'spec.json')
    if spec['script']!=digest(__file__):
        raise ValueError('Unregistered measurement script')
    write(path/'placement.json',pose()(spec['turn']))
    lamps.measure(path)


def control(config):
    drive=power(config)
    move=pose()
    def apply(trial):
        result=drive(trial)
        result['orientation']=move(trial['turn'])
        return result
    return apply


def study(path):
    record=read(path/'plan.json')
    r=bpy.context.scene.render
    if record['native']!=[r.resolution_x,r.resolution_y]:
        raise ValueError('Different parent camera')
    r.resolution_x,r.resolution_y=record['resolution']
    relay.study(path,control)


if __name__=='__main__':
    op,job=sys.argv[sys.argv.index('--')+1:]
    jobs={'measure':measure,'study':study,'prepare':lambda f:relay.prepare(f,'nested_turn',control)}
    jobs[op](Path(job).resolve())
