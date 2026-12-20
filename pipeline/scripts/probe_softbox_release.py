"""Move a measured emitter shape onto a packed document. Never alter the subject."""
from pathlib import Path
import sys
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene
from scripts.common import digest,read
from scripts.probe_eye_source import LAMPS,install,close,TARGET,PHOTO


def apply(record,outfile,sha):
    settings=read(record)
    if (not settings['chosen'] or settings['reason']!='confirmed' or not settings['retest']['passed']
            or bpy.context.scene['version']!=settings['version'] or digest(bpy.data.filepath)!=sha):
        raise ValueError('Softbox change did not pass the independent tests')
    cameras={k:bpy.data.scenes[k].camera.name for k in (TARGET,PHOTO)}
    transforms={obj.name:obj.matrix_world.copy() for obj in bpy.data.objects}
    which=settings['light']
    old=settings['basis']
    data=bpy.data.objects[LAMPS[which]].data
    if (data.shape!=old.get('shape','RECTANGLE') or not close([data.size,data.size_y],old['size'])
            or any(settings['chosen'][k]!=old[k] for k in ('location','color','power'))):
        raise ValueError('Power, colour or position is not registered')
    install(settings['chosen'],which)
    if (len(transforms)!=len(bpy.data.objects) or any(bpy.data.objects[k].matrix_world!=m for k,m in transforms.items())
            or any(bpy.data.scenes[k].camera.name!=name for k,name in cameras.items())):
        raise ValueError('A different part of the portrait was moved')
    bpy.context.preferences.filepaths.save_version=0
    scene.save(Path(outfile),pack=False)


if __name__=='__main__':
    apply(*sys.argv[sys.argv.index('--')+1:])
