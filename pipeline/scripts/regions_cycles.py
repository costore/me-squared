"""Render native-resolution crops. Preserve full-frame perspective and focus."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import read,write,digest
from scripts.plates import border,layout,request,fresh
from scripts.render import shot


def render(folder,only=None):
    plan=read(folder/'request.json')
    source=Path(bpy.data.filepath)
    name,size,count,limit,margin=[plan[k] for k in ('view','long_edge','samples','maximum','margin')]
    if request(source,name,size,count,limit,margin)!=plan:
        raise ValueError('Source changed since plate plan')
    with shot(name,size,count) as s:
        r=s.render
        if r.resolution_percentage!=100:
            raise ValueError('Resolution percentage must be 100')
        w,h=r.resolution_x,r.resolution_y
        jobs=layout(w,h,limit,margin)
        cam=s.camera
        data=dict(request=plan,image=name+'.png',source=source.name,
           scene=s.name,version=s['version'],samples=s.cycles.samples,
           threshold=s.cycles.adaptive_threshold,seed=s.cycles.seed,eye=cam.name,
           lens_mm=cam.data.lens,focus_m=cam.data.dof.focus_distance,dof=cam.data.dof.use_dof,
           position_m=list(cam.location),camera_matrix=[list(row) for row in cam.matrix_world],
           resolution=[w,h],transform=s.view_settings.view_transform,tiles=jobs,
           gamma=s.view_settings.gamma,exposure=s.view_settings.exposure)
        write(folder/'manifest.json',data)
        r.image_settings.color_depth='16'
        r.image_settings.color_mode='RGB'
        r.image_settings.file_format='PNG'
        r.use_persistent_data=True
        r.use_border=True
        r.use_crop_to_border=True
        for item in jobs:
            if only and item["index"] not in only:
                continue
            target=folder/('%03d.png'%item['index'])
            spec=dict(**plan,tile=item)
            if fresh(target,spec):
                continue
            start=time.monotonic()
            left,bottom,right,top=border(w,h,item['box'])
            r.border_min_x,r.border_min_y=0.,0.
            r.border_max_x,r.border_max_y=right,top
            r.border_min_x,r.border_min_y=left,bottom
            tmp=folder/'current.partial.png'
            scene.render(tmp)
            with tmp.open('rb') as f:
                f.seek(16)
                width=int.from_bytes(f.read(4),'big')
                height=int.from_bytes(f.read(4),'big')
                bits=int.from_bytes(f.read(1),'big')
            a,b,c,d=item['box']
            if (width,height,bits)!=(c-a,d-b,16):
                raise ValueError('Region dimensions or depth changed '+str((item,width,height,bits)))
            tmp.replace(target)
            write(target.with_suffix('.json'),dict(request=spec,device=s.cycles.device,sha256=digest(target),
                 seconds=time.monotonic()-start,engine='Cycles',blender=bpy.app.version_string))
            print('Region',item['index']+1,'of',len(jobs),name,flush=True)


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    render(Path(args[0]).resolve(),{int(x) for x in args[1:]})
