"""Use the other measured 110 mm camera for the normal macro plate protocol."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene,probe_plica_light as iris
from scripts.common import read,write,digest


def verify(view,ref):
    cam=view.camera
    if (cam.name!='Portrait • eye' or cam.data.dof.focus_distance!=ref['focus']
        or list(map(list,cam.matrix_world))!=ref['pose'] or cam.data.lens!=110. or not cam.data.dof.use_dof
        or bpy.data.libraries or any(im.source=='FILE' and not im.packed_file for im in bpy.data.images)):
        raise ValueError('Unregistered left camera')


def setup(doc):
    cfg=read(doc)
    if digest(__file__)!=cfg['worker'] or digest(bpy.data.filepath)!=cfg['original']:
        raise ValueError('Invalid left plate')
    s=bpy.context.scene
    right=s.camera
    left=bpy.data.objects[iris.SECOND]
    verify(s,cfg['right'])
    right.name=right.data.name='Portrait • eye R'
    left.name=left.data.name='Portrait • eye'
    s.camera=left
    bpy.context.view_layer.update()
    verify(s,cfg['left'])
    target=doc.with_name('portrait.blend')
    bpy.context.preferences.filepaths.save_version=0
    scene.save(target,pack=False)
    bpy.ops.wm.open_mainfile(filepath=str(target),load_ui=False,use_scripts=False)
    bpy.context.view_layer.update()
    verify(bpy.context.scene,cfg['left'])
    write(doc.with_name('saved.json'),dict(input=digest(doc),sha=digest(target)))


if __name__=='__main__':
    setup(Path(sys.argv[sys.argv.index('--')+1]))
