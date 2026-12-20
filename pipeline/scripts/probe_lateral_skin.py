"""Render calibrated lateral skin patches independently of the capture illumination."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene
from scripts.labial_light import install
from scripts.render import shot
from scripts.publish import groups,layout
from scripts.build_skin_material import MAIN
from scripts.common import CP,read,write,digest


def expose(folder):
    doc=folder/'plan.json'
    job=read(doc)
    if digest(bpy.data.filepath)!=job['model'] or digest(CP/job['field'])!=job['sha']:
        raise ValueError('Cheek scene and anatomical grid mismatch')
    groups(bpy.data.objects[MAIN])
    layout()
    with shot(job['camera'],job['size'],job['samples']) as s:
        r=s.render
        cam=s.camera
        s.cycles.seed=job['seed']
        s.cycles.use_animated_seed=False
        s.cycles.use_adaptive_sampling=False
        r.use_persistent_data=True
        r.image_settings.color_depth='16'
        matrix=np.asarray(cam.matrix_world)
        w,h=r.resolution_x,r.resolution_y
        deps=bpy.context.evaluated_depsgraph_get()
        proj=np.asarray(cam.calc_matrix_camera(deps,x=w,y=h,scale_x=1.,scale_y=1.))
        with np.load(CP/job['field']) as z:
            points=z['p']
        sign=-1 if job['camera'].startswith('right') else 1
        if matrix[0,3]*sign<.04:
            raise ValueError('Cheek and portrait angle are on opposite sides')
        ids=np.flatnonzero(points[:,0]*sign>0.)
        raw=scene.world(points[ids])
        screen=np.column_stack([raw,np.ones(len(raw))])@np.linalg.inv(matrix).T@proj.T
        xy=screen[:,:2]/screen[:,3:]*[w*.5,h*-.5]+[w*.5-.5,h*.5-.5]
        gutter=int(h*.016)
        l,t=np.maximum(0,np.floor(xy.min(0)-gutter).astype(int))
        u,b=np.minimum([w,h],np.ceil(xy.max(0)+gutter).astype(int))
        if min(u-l,b-t)<80 or r.resolution_percentage!=100:
            raise ValueError('Incomplete cheek crop')
        r.use_border=True
        r.use_crop_to_border=False
        r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=l/w,u/w,1.-b/h,1.-t/h
        rays=folder/'camera.npz'
        if not rays.exists():
            temp=folder/'camera.tmp.npz'
            np.savez(temp,xy=xy,index=ids)
            temp.replace(rays)
        with np.load(rays) as old:
            if not np.array_equal(old['index'],ids) or np.max(np.abs(old['xy']-xy))>1.e-5:
                raise ValueError('Camera did not return to the measured subject')
        rows=[]
        for i,trial in enumerate(job['trials']):
            frame=folder/f'{i:03d}.png'
            marker=frame.with_suffix('.json')
            if not frame.is_file():
                # Every nonzero trial replaces the complete set of measured channels.
                if i:
                    if trial['channels'].keys()!=dict.fromkeys(('albedo','pores','roughness','film')).keys():
                        raise ValueError('Uncontrolled skin channel')
                    install(CP/trial['folder'],trial)
                    bpy.context.view_layer.update()
                tmp=frame.with_suffix('.partial.png')
                scene.render(tmp)
                write(marker,dict(plan=digest(doc),number=i,device=s.cycles.device,sha=digest(tmp),
                    trial=trial['index'],lens=cam.data.lens,position=matrix,rays=digest(rays)))
                tmp.replace(frame)
            row=read(marker)
            if (row['trial']!=trial['index'] or row['plan']!=digest(doc) or row['rays']!=digest(rays)
                      or digest(frame)!=row['sha']):
                raise ValueError('Unverified profile patch')
            rows.append(row)
        write(folder/'crop.json',dict(bounds=[l,t,u,b],file=digest(rays),input=digest(doc)))
        write(folder/'series.json',rows)


if __name__=='__main__':
    expose(Path(sys.argv[sys.argv.index('--')+1]).resolve())
