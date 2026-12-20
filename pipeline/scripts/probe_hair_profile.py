"""Studio relight under identical seeds with the same editable Curve datablock."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene
from scripts.common import CP,read,write,digest
from scripts.render import shot
from scripts.shaft_flow import control


def study(folder):
    file=folder/'request.json'
    job=read(file)
    if digest(bpy.data.filepath)!=job['sha']:
        raise ValueError('Different lamp scene')
    doc=job['motion']
    with shot(job['view'],job['size'],job['samples']) as s:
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
        with np.load(CP/doc['file']) as z:
            raw=scene.world(z['points'][0,:,0])
        screen=np.column_stack([raw,np.ones(len(raw))])@np.linalg.inv(matrix).T@proj.T
        xy=screen[:,:2]/screen[:,3:]*[w*.5,h*-.5]+[w*.5-.5,h*.5-.5]
        pad=round(.028*h)
        l,t=np.maximum(0,np.floor(np.min(xy,axis=0)-pad).astype(int))
        u,b=np.minimum([w,h],np.ceil(np.max(xy,axis=0)+pad).astype(int))
        r.use_border=True
        r.use_crop_to_border=False
        r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=l/w,u/w,1.-b/h,1.-t/h
        np.savez(folder/'positions.npz',xy=xy)
        edit=control(doc)
        rows=[]
        for i,k in enumerate(job['modes']):
            f=folder/f'{i:03d}.png'
            rec=f.with_suffix('.json')
            if not f.exists():
                pose=edit(k)
                tmp=f.with_suffix('.partial.png')
                scene.render(tmp)
                write(rec,dict(plan=digest(file),sha=digest(tmp),pose=pose,mode=k,device=s.cycles.device))
                tmp.replace(f)
            info=read(rec)
            if info['sha']!=digest(f) or info['mode']!=k or info['plan']!=digest(file):
                raise ValueError('Different relight')
            rows.append(info)
        write(folder/'profiles.json',dict(input=digest(file),positions=digest(folder/'positions.npz'),
            images=rows,rect=[l,t,u,b],lens=cam.data.lens,camera=matrix))


if __name__=='__main__':
    study(Path(sys.argv[sys.argv.index('--')+1]))
