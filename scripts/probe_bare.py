"""Capture a single isolated physical hair system and the same view with those guides removed."""
from pathlib import Path
import bpy
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene
from scripts.common import read,write,digest


def render(folder):
    request=folder/'isolation.json'
    plan=read(request)
    if plan['scene']!=digest(bpy.data.filepath):
        raise RuntimeError('Hair occlusion bound to another fitted exposure')
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')==plan['system'])
    s=bpy.context.scene
    device=scene.device()
    s.cycles.seed=plan['seed']
    s.cycles.samples=plan['samples']
    s.cycles.use_adaptive_sampling=False
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.use_persistent_data=True
    s.render.image_settings.color_depth='16'
    w,h=plan['wh']
    a,b,c,d=plan['box']
    s.render.border_min_x=max(.0,a/w)
    s.render.border_max_x=min(1.,c/w)
    s.render.border_min_y=max(.0,1.-d/h)
    s.render.border_max_y=min(1.,1.-b/h)
    results={}
    for visible in [True,False]:
        path=folder/('trace.png' if visible else 'isolated_'+plan['system']+'.png')
        obj.hide_render=not visible
        if not path.exists():
            tmp=path.with_suffix('.pending.png')
            scene.render(tmp)
            tmp.replace(path)
        results[path.name]=digest(path)
    write(folder/'occlusion.json',dict(files=results,device=device,request=digest(request)))


if __name__=='__main__':
    render(Path(sys.argv[sys.argv.index('--')+1]))
