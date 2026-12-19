"""Measure a bounded deformation series on a crop of the same full-frame camera."""
import sys
from pathlib import Path
import numpy as np
import bpy

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene
from scripts.build_skin_material import MAIN
from scripts.probe_shape import initial
from scripts.common import read,write,digest


def run(folder):
    header=folder/'spec.json'
    data=read(header)
    if digest(bpy.data.filepath)!=data['scene'] or digest(folder/'delta.npy')!=data['shift']:
        raise RuntimeError('Different model or deformation set')
    changes=np.load(folder/'delta.npy')
    s=bpy.context.scene
    device=scene.device()
    s.cycles.use_adaptive_sampling=False
    s.cycles.samples=data['samples']
    s.cycles.seed=data['seed']
    s.cycles.use_animated_seed=False
    s.render.use_persistent_data=True
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.image_settings.color_depth='16'
    w,h=data['wh']
    a,b,c,d=data['box']
    s.render.border_min_x=max(0.,(a-22)/w)
    s.render.border_max_x=min(1.,(c+22)/w)
    s.render.border_min_y=max(0.,1.-(d+22)/h)
    s.render.border_max_y=min(1.,1.-(b-22)/h)
    pose=bpy.data.objects[MAIN].data.shape_keys.key_blocks['Photo expression']
    if abs(pose.value-1.)>.0001:
        raise ValueError('Pose not visible')
    before=initial(pose)
    def set_key(points):
        pose.data.foreach_set('co',np.ascontiguousarray(points,'f').ravel())
        pose.id_data.update_tag()
        bpy.context.view_layer.update()
    stamps=[]
    for index,delta in enumerate(changes):
        dst=folder/f'{index:03d}.png'
        if not dst.exists():
            if delta.shape!=before.shape or not np.isfinite(delta).all() or np.linalg.norm(delta,axis=1).max()>2.:
                raise ValueError('Motion outside the local region trust interval')
            set_key(before+scene.world(delta))
            tmp=dst.with_suffix('.staging.png')
            scene.render(tmp)
            tmp.replace(dst)
        stamps.append(digest(dst))
        print('Regional exposure',index+1,len(changes),flush=True)
    set_key(before)
    write(folder/'status.json',dict(header=digest(header),images=stamps,device=device,
        restored=bool(np.array_equal(initial(pose),before))))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
