"""Photometric calibration on the original camera with all real fixture, lens and head geometry."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import probe_layers,probe_ambient_portrait as bench,scene
from scripts.common import read,write,digest
from scripts.publish import TITLES


def measure(folder):
    src=read(folder/'spec.json')
    if (src['source']!=digest(bpy.data.filepath) or src['worker']!=digest(__file__) or
        src['layers']!=digest(probe_layers.__file__) or src['frame']!=digest(bench.__file__)):
        raise ValueError('Input changed')
    s=bpy.data.scenes[TITLES[1]]
    bpy.context.window.scene=s
    bpy.context.view_layer.update()
    state=bench.state(s)
    if any(state[k]!=v for k,v in src['response'].items()) or len(state['lights'])<=1:
        raise ValueError('Changed photo response')
    scale=src['settings']['size']
    r=s.render
    r.resolution_y=scale
    r.resolution_x=round(scale*src['size'][0]/src['size'][1])
    r.use_border=r.use_crop_to_border=False
    r.filepath='//camera.png'
    s.cycles.samples=src['settings']['samples']
    s.cycles.seed=src['settings']['seed']
    s.cycles.use_adaptive_sampling=s.cycles.use_animated_seed=False
    s.cycles.use_denoising=False
    fitting={}
    for key,name in src['sources'].items():
        if name is None or name=='WORLD':
            continue
        o=s.view_layers[0].objects[name]
        if o.type!='LIGHT' or o.hide_render or o.data.users!=1:
            raise ValueError('Unexpected fixture')
        fitting[key]=dict(energy=o.data.energy,color=list(o.data.color),pose=list(map(list,o.matrix_world)),
                size=o.data.size,glossy=o.visible_glossy,transmission=o.visible_transmission)
    bpy.context.preferences.filepaths.save_version=0
    scene.device()
    path=folder/'camera.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(path.resolve()),compress=True,copy=True)
    write(folder/'fixtures.json',dict(state=state,source=digest(path),lights=fitting))
    probe_layers.capture(folder)


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
