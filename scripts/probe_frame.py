"""Synchronized Cycles exposures for a variable eyeglass section, on the original camera."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene,frame_section
from scripts.common import read,digest,write


def run(directory):
    path=directory/'request.json'
    job=read(path)
    source=Path(bpy.data.filepath)
    if digest(source)!=job['sha']:
        raise ValueError('Unregistered source camera')
    base=frame_section.read_state(source.parent)
    s=bpy.context.scene
    dev=scene.device()
    s.cycles.seed=job['seed']
    s.cycles.samples=job['samples']
    s.cycles.use_adaptive_sampling=False
    s.render.use_persistent_data=True
    s.render.image_settings.color_depth='16'
    s.render.use_border=True
    s.render.use_crop_to_border=False
    a,b,c,d=job['box']
    w,h=job['wh']
    s.render.border_min_x=max(.0,a/w)
    s.render.border_max_x=min(1.,c/w)
    s.render.border_min_y=max(.0,1.-d/h)
    s.render.border_max_y=min(1.,1.-b/h)
    rows=[]
    for i,action in enumerate(job['options']):
        png=directory/f'{i:02d}.png'
        if not png.exists():
            info=frame_section.apply(base,action)
            tmp=png.with_suffix('.tmp.png')
            scene.render(tmp)
            write(png.with_suffix('.json'),dict(stats=info,device=dev,image=digest(tmp),
                    request=digest(path),index=i))
            tmp.replace(png)
        row=read(png.with_suffix('.json'))
        if row['request']!=digest(path) or row['image']!=digest(png) or row['index']!=i:
            raise ValueError('Stale probe '+str(png))
        print('Section',i,dev,flush=True)
        rows.append(row)
    write(directory/'result.json',dict(rows=rows,request=digest(path)))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
