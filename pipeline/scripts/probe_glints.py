"""Linear transfer of light through the complete eye, brow and glasses assembly."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import CP,ROOT,read,write,digest
from scripts import scene


def border(s):
    coords=[x['observed'] for x in read(CP/'06_features/fit.json')['eyes']]
    cam=read(CP/'03_relief/fit.json')['cameras'][0]
    w,h=cam['width'],cam['height']
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.border_min_x=max(.0,min((u-3.9*r)/w for u,v,r in coords))
    s.render.border_max_x=min(1.,max((u+3.9*r)/w for u,v,r in coords))
    s.render.border_max_y=min(1.,1.-min((v-1.45*r)/h for u,v,r in coords))
    s.render.border_min_y=max(.0,1.-max((v+1.45*r)/h for u,v,r in coords))


def sample(folder):
    s=bpy.context.scene
    device=scene.device()
    opt=read(ROOT/'configs/eyelight.json')
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.exr_codec='ZIP'
    s.cycles.samples=opt['probe_samples']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=False
    s.render.use_persistent_data=True
    border(s)
    sky=s.world.node_tree
    env=sky.nodes['Reflected studio']
    fixed=sky.nodes['Ambient']
    main=list(bpy.data.collections['07 • Reference lights'].objects)
    for idx,light in enumerate(main):
        if light.name.startswith('Eyelight'):
            raise ValueError('Need a reference without additional eyelights')
    scene.catchlights(opt['illuminants'])
    lamps=[light for light in bpy.data.collections['07 • Reference lights'].objects
                        if light.name.startswith('Eyelight')]
    assert len(lamps)==len(opt['illuminants'])
    for light in lamps:
        light.data.shape='ELLIPSE'
        light.hide_render=True
    folder.mkdir(exist_ok=True,parents=True)
    def render(key):
        path=folder/(key+'.exr')
        if path.is_file():
            return
        tmp=folder/(key+'.partial.exr')
        scene.render(tmp)
        tmp.replace(path)
    power=env.inputs['Strength'].default_value
    env.inputs['Strength'].default_value=0.
    render('base')
    for light in main:
        light.hide_render=True
    fixed.inputs['Strength'].default_value=0.
    env.inputs['Strength'].default_value=power
    render('room')
    source=env.inputs['Color']
    sky.links.remove(source.links[0])
    source.default_value=(1.,.977,.954,1.)
    env.inputs['Strength'].default_value=1.
    render('studio')
    env.inputs['Strength'].default_value=0.
    for j,light in enumerate(lamps):
        light.hide_render=False
        render('soft%d'%j)
        light.hide_render=True
    write(folder/'complete.json',dict(samples=opt['probe_samples'],backend=device,
          parent=digest(Path(bpy.data.filepath)),exr_count=3+len(lamps)))


if __name__=='__main__':
    sample(Path(sys.argv[sys.argv.index('--')+1]).resolve())
