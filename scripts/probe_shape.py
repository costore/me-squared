"""Measure derivatives of the full scene using true Posed-key perturbations in Blender."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene
from scripts.common import read,write,digest
from scripts.build_skin_material import MAIN


def initial(key):
    result=np.empty(len(key.data)*3,dtype='f')
    key.data.foreach_get('co',result)
    return result.reshape(-1,3)


def set_pose(key,base,mm):
    if mm.shape!=base.shape or not np.isfinite(mm).all() or np.max(abs(mm))>.42:
        raise ValueError('Invalid motion for a depth derivative')
    key.data.foreach_set('co',np.ascontiguousarray(base+scene.world(mm),dtype='f').ravel())
    key.id_data.update_tag()
    bpy.context.view_layer.update()


def run(directory):
    meta=read(directory/'setup.json')
    if digest(bpy.data.filepath)!=meta['scene'] or digest(directory/'steps.npy')!=meta['experiment']:
        raise ValueError('Model or perturbations changed during the transport study')
    opt=meta['settings']
    variations=np.load(directory/'steps.npy')
    s=bpy.context.scene
    device=scene.device()
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.exr_codec='ZIP'
    s.render.resolution_percentage=opt['resolution']
    s.render.use_persistent_data=True
    s.cycles.samples=opt['probe_spp']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=True
    s.cycles.use_animated_seed=False
    key=bpy.data.objects[MAIN].data.shape_keys.key_blocks['Photo expression']
    if abs(key.value-1.)>.0001:
        raise ValueError('The measured shape is not visible')
    base=initial(key)
    stamp=digest(directory/'setup.json')
    records=[]
    for j,offset in enumerate(variations):
        for i,sign in enumerate((1,-1)):
            filename=directory/('%02d.exr'%(2*j+i))
            side=filename.with_suffix('.json')
            if side.is_file() and filename.is_file():
                last=read(side)
                if last['study']==stamp and last['image']==digest(filename):
                    records.append(last)
                    continue
            clock=time.monotonic()
            set_pose(key,base,sign*offset)
            tmp=filename.with_suffix('.partial.exr')
            scene.render(tmp)
            tmp.replace(filename)
            record=dict(study=stamp,mode=j,sign=sign,image=digest(filename),device=device,elapsed_s=time.monotonic()-clock)
            write(side,record)
            records.append(record)
            print('Shape derivative',len(records),'of',2*len(variations),flush=True)
    set_pose(key,base,np.zeros_like(base))
    write(directory/'verified.json',dict(study=stamp,count=len(records),restored=bool(np.array_equal(initial(key),base))))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
