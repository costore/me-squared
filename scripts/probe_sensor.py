"""A paired sensor study without compositor sharpening or changes to the source photos."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import read,write,digest
from scripts import scene


def setup(s,opt):
    s.cycles.pixel_filter_type='BLACKMAN_HARRIS'
    s.cycles.filter_width=opt['width']
    s.render.filter_size=opt['width']
    s.cycles_curves.shape=opt['shape']


def measure(folder):
    opt=read(folder/'settings.json')
    if digest(bpy.data.filepath)!=opt['parent']:
        raise ValueError('Loaded scene and sensor settings do not match')
    s=bpy.context.scene
    setup(s,opt['parameters'])
    device=scene.device()
    s.cycles.samples=opt['samples']
    s.cycles.seed=opt['seeds'][0]
    s.render.image_settings.file_format='PNG'
    s.render.image_settings.color_depth='16'
    s.render.use_persistent_data=True
    blend=folder/'portrait.blend'
    if not blend.exists():
        s.render.filepath='//seed_%d.png'%s.cycles.seed
        scene.save(blend,pack=False)
    files={blend.name:digest(blend)}
    for seed in opt['seeds']:
        path=folder/('seed_%d.png'%seed)
        if not path.exists():
            s.cycles.seed=seed
            partial=path.with_suffix('.working.png')
            scene.render(partial)
            partial.replace(path)
        files[path.name]=digest(path)
    write(folder/'complete.json',dict(files=files,device=device))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
