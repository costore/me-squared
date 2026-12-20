"""Set up a separate portrait rig in memory and render a camera-controlled pair."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.probe_hair_profile import study
from scripts.publish import groups,layout
from scripts.build_skin_material import MAIN

if __name__=='__main__':
    folder=Path(sys.argv[sys.argv.index('--')+1]).resolve()
    groups(bpy.data.objects[MAIN])
    layout()
    study(folder)
