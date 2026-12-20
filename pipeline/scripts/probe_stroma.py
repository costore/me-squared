"""Screen both iris shells and the curved scleral tint in the real optical path."""
import sys
from pathlib import Path
import bpy

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene
from scripts.iris_nodes import prepare, adjust
from scripts.common import read,write,digest


def screen(folder):
    request=folder/'plan.json'
    plan=read(request)
    if plan['previous']!=digest(bpy.data.filepath):
        raise ValueError('Iris experiment has changed since the bracket plan')
    s=bpy.context.scene
    device=scene.device()
    cfg=plan['cfg']
    s.cycles.seed=cfg['test_seed']
    s.cycles.samples=cfg['lens_samples']
    s.cycles.use_adaptive_sampling=False
    s.render.use_persistent_data=True
    s.render.image_settings.color_depth='16'
    s.render.use_border=True
    s.render.use_crop_to_border=False
    w,h=plan['shape']
    l,t,r,b=plan['box']
    s.render.border_min_x=max(0.,(l-10)/w)
    s.render.border_max_x=min(1.,(r+10)/w)
    s.render.border_min_y=max(0.,1.-(b+10)/h)
    s.render.border_max_y=min(1.,1.-(t-10)/h)
    files=[]
    handles=[]
    for i,item in enumerate([{}]+cfg['alternatives']):
        path=folder/f'{i:02d}.png'
        if not path.is_file():
            if i:
                if not handles:
                    handles=prepare(plan['material'])
                adjust(handles,item)
            temp=path.with_suffix('.staging.png')
            scene.render(temp)
            temp.replace(path)
        files.append(digest(path))
        print('Stromal setting',i,'of',len(cfg['alternatives']),flush=True)
    write(folder/'status.json',dict(input=digest(request),device=device,files=files))


if __name__=='__main__':
    screen(Path(sys.argv[sys.argv.index('--')+1]))
