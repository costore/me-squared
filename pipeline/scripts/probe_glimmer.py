"""Control the spectrum of a single physical panel without altering its dimensions or placement."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import read
from scripts import probe_relay as rig
from scripts.probe_emitter_balance import control


if __name__=='__main__':
    op,name=sys.argv[sys.argv.index('--')+1:]
    folder=Path(name).resolve()
    if op=='prepare':
        rig.prepare(folder,'glimmer',control)
    elif op=='proof':
        plan=read(folder/'plan.json')
        r=bpy.context.scene.render
        if [r.resolution_x,r.resolution_y]!=plan['native']:
            raise ValueError('Mismatched lens camera')
        r.resolution_x,r.resolution_y=plan['resolution']
        rig.study(folder,control)
    else:
        raise ValueError('Unexpected glimmer operation')
