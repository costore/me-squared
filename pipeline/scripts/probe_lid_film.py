"""Apply a local skin correction or re-light paired material states without a spectacle reflection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import ROOT,read,digest
from scripts.probe_pigment_delta import prepare,controller


def relight(folder):
    from scripts.probe_relay import study
    from scripts.probe_skin_transport import lighting
    scene=bpy.context.scene
    setup=ROOT/'configs/skin-transport.json'
    spec=read(folder/'plan.json')
    if spec['studio']!=digest(setup) or not all(row['bare'] for row in spec['trials']):
        raise ValueError('Changed independent lighting or lens control')
    lighting(scene,read(setup))
    study(folder,controller)


if __name__=='__main__':
    action,dst=sys.argv[sys.argv.index('--')+1:]
    folder=Path(dst).resolve()
    if action=='prepare':
        prepare(folder,'lid_film')
    elif action=='relight':
        relight(folder)
    else:
        raise ValueError('Expected a paired lighting inspection or material installation')
