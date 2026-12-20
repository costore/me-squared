"""Photograph-matched material edit plus a separate neutral softbox check without frames."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.probe_pigment_delta import prepare,controller
from scripts.probe_skin_transport import lighting
from scripts.common import read


def shifted(plan):
    if not all(row['bare'] and not row['hide_brows'] for row in plan['trials']):
        raise ValueError('Expected an unobstructed brow ridge')
    s=bpy.context.scene
    lighting(s,plan['shift'])
    lamps=[o for o in s.objects if o.type=='LIGHT' and not o.hide_render]
    if (len(lamps)!=len(plan['shift']['lamps']) or any(not o.name.startswith('Check • ') for o in lamps)
                or s.world.node_tree.nodes['Ambient'].inputs[1].default_value<=0):
        raise ValueError('Incomplete lighting change')
    edit=controller(plan)
    def apply(trial):
        return dict(edit(trial),neutral=len(lamps))
    return apply


if __name__=='__main__':
    action,path=sys.argv[sys.argv.index('--')+1:]
    folder=Path(path).resolve()
    if action=='prepare':
        prepare(folder,'glabella')
    elif action=='lighting':
        from scripts.probe_relay import study
        study(folder,shifted)
    else:
        raise ValueError('Expected a pigment probe or a native edit')
