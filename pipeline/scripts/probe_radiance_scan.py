"""Acquire one unclipped RGB sensor response for a single known incident radiance field."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene,probe_ambient_portrait as bench,probe_incident_light,probe_incident_turn as setup
from scripts.common import digest,read,write
from scripts.publish import TITLES


def expose(doc):
    root=doc.parent
    basis=read(root.parent/'basis.json')
    spec=read(doc)
    if (digest(__file__)!=basis['worker'] or digest(setup.__file__)!=basis['check']
        or digest(bench.__file__)!=basis['prepare'] or digest(bpy.data.filepath)!=basis['source']
        or digest(probe_incident_light.__file__)!=basis['room'] or digest(root.parent/'basis.json')!=spec['input']):
        raise ValueError('Changed scan worker, calibration or subject')
    src=bpy.data.scenes[TITLES[1]]
    original={k:bench.state(bpy.data.scenes[k]) for k in TITLES}
    if any(bench.state(src)[k]!=v for k,v in basis['response'].items()):
        raise ValueError('Different sensor response')
    plate=bench.create(src,spec)
    setup.apply(plate,spec['light'])
    plate.cycles.use_adaptive_sampling=False
    plate.cycles.use_denoising=False
    plate.cycles.sample_clamp_indirect=0.
    plate.cycles.sample_clamp_direct=0.
    plate.render.filepath='//check.png'
    plate['Radiance calibration']='Known environment response. Linear 32-bit EXR before the camera transform.'
    bpy.context.view_layer.update()
    state=bench.state(plate)
    bpy.context.preferences.filepaths.save_version=0
    model=root/'portrait.blend'
    scene.save(model,pack=False)
    bpy.ops.wm.open_mainfile(filepath=str(model),load_ui=False,use_scripts=False)
    plate=bpy.data.scenes[state['name']]
    bpy.context.window.scene=plate
    bpy.context.view_layer.update()
    check=plate.cycles
    if (not plate.use_fake_user or bench.state(plate)!=state or check.use_adaptive_sampling
        or check.use_denoising or max(check.sample_clamp_indirect,check.sample_clamp_direct)>0.
        or any(bench.state(bpy.data.scenes[k])!=original[k] for k in TITLES)
        or any(i.source=='FILE' and not i.packed_file for i in bpy.data.images)):
        raise ValueError('Changed metering setup')
    setup.verify(plate,spec['light'])
    device=scene.device()
    if device!='CPU':
        raise ValueError('Different sensor backend')
    r=plate.render
    r.image_settings.file_format='OPEN_EXR'
    r.image_settings.color_depth='32'
    r.image_settings.color_mode='RGB'
    r.image_settings.exr_codec='ZIP'
    raw=root/'transport.exr'
    scene.render(raw)
    image=root/'check.png'
    r.image_settings.file_format='PNG'
    r.image_settings.color_depth='16'
    r.image_settings.color_mode='RGB'
    bpy.data.images['Render Result'].save_render(filepath=str(image),scene=plate)
    write(root/'meter.json',dict(source=digest(doc),model=digest(model),image=digest(image),raw=digest(raw),
        seed=check.seed,samples=check.samples,device=device,state=state,reopened=True))


if __name__=='__main__':
    expose(Path(sys.argv[sys.argv.index('--')+1]))
