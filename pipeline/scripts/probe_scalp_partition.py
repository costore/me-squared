"""Record visible root positions and per-camera hair and pigment differences."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import bpy
from scripts.publish import groups,layout
from scripts.build_skin_material import MAIN
from scripts.render import shot
from scripts.common import CP,read,write,digest
from scripts import scene
from scripts.shaft_flow import control
from scripts.labial_light import install


def study(folder):
    doc=folder/'plan.json'
    job=read(doc)
    if job['model']!=digest(bpy.data.filepath):
        raise ValueError('Incorrect scalp version')
    groups(bpy.data.objects[MAIN])
    layout()
    with shot(job['camera'],job['size'],job['samples']) as s:
        cam=s.camera
        r=s.render
        s.cycles.seed=job['seed']
        s.cycles.use_animated_seed=False
        s.cycles.use_adaptive_sampling=False
        r.use_persistent_data=True
        r.image_settings.color_depth='16'
        matrix=np.asarray(cam.matrix_world)
        w,h=r.resolution_x,r.resolution_y
        deps=bpy.context.evaluated_depsgraph_get()
        proj=np.asarray(cam.calc_matrix_camera(deps,x=w,y=h,scale_x=1.,scale_y=1.))
        info=job['motion']
        with np.load(CP/info['file']) as z:
            raw=scene.world(z['points'][0,:,0])
        screen=np.column_stack([raw,np.ones(len(raw))])@np.linalg.inv(matrix).T@proj.T
        xy=screen[:,:2]/screen[:,3:]*[w*.5,h*-.5]+[w*.5-.5,h*.5-.5]
        pad=round(.024*h)
        l,t=np.maximum(0,np.floor(np.min(xy,axis=0)-pad).astype(int))
        u,b=np.minimum([w,h],np.ceil(np.max(xy,axis=0)+pad).astype(int))
        if 'rect' in job:
            l,t,u,b=job['rect']
        r.use_border=True
        r.use_crop_to_border=False
        r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=l/w,u/w,1.-b/h,1.-t/h
        xy_file=folder/'positions.npz'
        if not xy_file.is_file():
            tmp=folder/'positions.tmp.npz'
            np.savez(tmp,xy=xy)
            tmp.replace(xy_file)
        with np.load(xy_file) as z:
            if np.max(abs(xy-z['xy']))>1.e-5:
                raise ValueError('Mismatched study camera')
        hair=next(k for k in s.objects if k.type=='CURVES' and k.get('region')=='scalp')
        if hair.hide_render:
            raise ValueError('Inactive scalp')
        move=control(info)
        rows=[]
        for j,k in enumerate(job['trials']):
            path=folder/f'{j:03d}.png'
            rec=path.with_suffix('.json')
            if not path.is_file():
                hair.hide_render=k['hide']
                pose=move(k['mode'])
                if k.get('channels'):
                    install(CP/k['folder'],k)
                bpy.context.view_layer.update()
                temp=path.with_suffix('.partial.png')
                scene.render(temp)
                write(rec,dict(plan=digest(doc),number=j,pose=pose,hidden=hair.hide_render,device=s.cycles.device,
                   channels=k.get('channels',{}),position=matrix,lens=cam.data.lens,sha=digest(temp)))
                temp.replace(path)
            row=read(rec)
            if (row['plan']!=digest(doc) or row['sha']!=digest(path) or row['hidden']!=k['hide']
                  or row['channels']!=k.get('channels',{}) or row['pose']['index']!=k['mode']):
                raise ValueError('Inconsistent scalp exposure')
            rows.append(row)
        write(folder/'projection.json',dict(rect=[l,t,u,b],sha=digest(xy_file),source=digest(doc)))
        write(folder/'series.json',rows)


if __name__=='__main__':
    study(Path(sys.argv[sys.argv.index('--')+1]).resolve())
