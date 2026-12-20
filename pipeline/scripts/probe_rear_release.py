"""Add the rear area source approved for this exact studio, preserving the subject."""
from pathlib import Path
import sys
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import digest,read
from scripts import scene
from scripts.probe_rear_fill import install,NAME,LOWER,TARGET,PHOTO


def apply(settings,out,sha):
    s=bpy.context.scene
    if (s.name!=TARGET or s['version']!=settings['profile'] or digest(bpy.data.filepath)!=sha
            or NAME in bpy.data.objects or LOWER in bpy.data.objects or not settings['chosen'] or not settings['pair']['accepted']):
        raise ValueError('Different portrait or rejected rear light')
    bpy.context.preferences.filepaths.save_version=0
    anchors={o.name:o.matrix_world.copy() for o in bpy.data.objects}
    cameras={k:bpy.data.scenes[k].camera.name for k in (TARGET,PHOTO)}
    install(settings['chosen'])
    expected=len(anchors)+1+int('nape' in settings['chosen'])
    if (len(bpy.data.objects)!=expected or any(bpy.data.objects[k].matrix_world!=m for k,m in anchors.items())
            or any(bpy.data.scenes[k].camera.name!=name for k,name in cameras.items())):
        raise ValueError('Studio change moved the head, camera or another source')
    scene.save(out,pack=False)


if __name__=='__main__':
    path,out,sha=sys.argv[sys.argv.index('--')+1:]
    apply(read(path),Path(out),sha)
