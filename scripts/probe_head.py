"""Cycles observations of known multiregion depth changes. Never mutate the saved head."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene
from scripts.common import read,write,digest
from scripts.build_skin_material import MAIN
from scripts.probe_shape import initial


def attachments(data):
    rows=[]
    for obj in bpy.context.scene.objects:
        if obj.type!='CURVES' or not obj.get('region'):
            continue
        key=obj['region']
        points=obj.data.attributes['position'].data
        p=np.empty(len(points)*3,dtype='f')
        points.foreach_get('vector',p)
        n=len(obj.data.curves)
        shape=data[key+'_basis']
        if n!=len(shape) or len(points)%n:
            raise ValueError('Hair no longer corresponds to the measured geometry')
        rows.append((obj,p.reshape(n,-1,3),shape,data[key+'_rays']))
    return rows


def apply(key,base,move,rows,coef):
    key.data.foreach_set('co',np.ascontiguousarray(base+scene.world(move),dtype='f').ravel())
    key.id_data.update_tag()
    for obj,rest,basis,ray in rows:
        offset=scene.world((basis@coef)[:,None]*ray)
        position=np.ascontiguousarray(rest+offset[:,None,:],dtype='f')
        obj.data.attributes['position'].data.foreach_set('vector',position.ravel())
        obj.data.update_tag()
    bpy.context.view_layer.update()


def run(folder):
    source=folder/'plan.json'
    spec=read(source)
    if digest(bpy.data.filepath)!=spec['scene'] or digest(folder/'probes.npz')!=spec['variants']:
        raise ValueError('Outdated calibration data')
    s=bpy.context.scene
    device=scene.device()
    s.render.image_settings.file_format='PNG'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.color_depth='16'
    s.render.resolution_percentage=spec['resolution']
    s.render.use_persistent_data=True
    s.cycles.samples=spec['samples']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=True
    s.cycles.use_animated_seed=False
    key=bpy.data.objects[MAIN].data.shape_keys.key_blocks['Photo expression']
    if abs(key.value-1.)>.0001:
        raise ValueError('Photo pose disabled')
    rest=initial(key)
    with np.load(folder/'probes.npz') as data:
        moves=data['moves']
        hair=attachments(data)
    code=np.asarray(spec['study']['coefficients'])
    if not np.isfinite(moves).all() or np.abs(moves).max()>spec['safety_mm']+1.e-4 or not hair:
        raise ValueError('Invalid displacement probes')
    stamp=digest(source)
    results=[]
    for i,(move,coef) in enumerate(zip(moves,code,strict=True)):
        name=folder/('%02d.png'%i)
        side=name.with_suffix('.json')
        if side.exists() and name.exists() and read(side)['image']==digest(name) and read(side)['plan']==stamp:
            results.append(read(side)['image'])
            continue
        start=time.monotonic()
        apply(key,rest,move,hair,coef)
        tmp=name.with_suffix('.partial.png')
        scene.render(tmp)
        tmp.replace(name)
        results.append(digest(name))
        write(side,dict(plan=stamp,image=results[-1],device=device,elapsed_s=time.monotonic()-start))
        print('Head probe',i+1,len(code),flush=True)
    i=spec['study']['neutral']
    apply(key,rest,moves[i],hair,code[i])
    valid=np.array_equal(initial(key),rest)
    for obj,p,_,_ in hair:
        actual=np.empty(p.size,dtype='f')
        obj.data.attributes['position'].data.foreach_get('vector',actual)
        valid=valid and np.array_equal(actual,p.ravel())
    write(folder/'verification.json',dict(plan=stamp,restored=bool(valid),images=results,groom=len(hair)))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
