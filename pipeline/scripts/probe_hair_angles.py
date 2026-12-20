"""Render one depth-combed scalp in registered front and portrait cameras."""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import render,plates,scene,shaft_flow
from scripts.build_skin_material import MAIN
from scripts.common import read,write,digest,CP


def state(spec):
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='scalp')
    hair=obj.data
    n=spec['request']['initial']
    if len(hair.curves)!=n or not obj.matrix_world.is_identity:
        raise ValueError('Wrong groom')
    pos=hair.attributes['position'].data
    rad=hair.attributes['radius'].data
    xyz=np.empty((len(pos),3),'f')
    width=np.empty(len(rad),'f')
    pos.foreach_get('vector',xyz.ravel())
    rad.foreach_get('value',width)
    xyz=xyz.reshape(n,-1,3)
    width=width.reshape(n,-1)
    file=CP/spec['request']['file']
    if spec['request']['digest']!=digest(file):
        raise ValueError('Unknown comb')
    idx=spec['index']
    with np.load(file) as m:
        loc=m['ids']
        base=m['points'][idx]
        radii=m['radii'][idx]
        if (np.max(abs(xyz[loc]-scene.world(base)))>1.5e-7 or np.max(abs(width[loc]-radii*.001))>1.e-8):
            raise ValueError('Unregistered curve geometry')
    head=bpy.data.objects[MAIN].data
    if bool(obj.hide_render)!=spec['hide'] or abs(head.shape_keys.key_blocks['Photo expression'].value-1.)>1.e-7:
        raise ValueError('Unregistered scalp visibility or expression')
    return dict(n=n,sha=hashlib.sha256(xyz.tobytes()+width.tobytes()).hexdigest(),
            anchors=hashlib.sha256(xyz[:,0].tobytes()).hexdigest(),cage=len(head.polygons),
            attachments=len(obj.modifiers),hidden=obj.hide_render)


def create(folder,doc):
    basis=doc['request']
    if bpy.context.scene.get('version')!=basis['source'] or digest(bpy.data.filepath)!=basis['scene']:
        raise ValueError('Wrong selected portrait')
    if doc['index']:
        shaft_flow.control(basis)(doc['index'])
    if doc['hide']:
        next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='scalp').hide_render=True
    bpy.context.scene['Scalp comparison']=doc['label']
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.view_layer.update()
    geometry=state(doc)
    asset=folder/'portrait.blend'
    scene.save(asset,pack=False)
    write(folder/'stored.json',dict(input=digest(folder/'setup.json'),sha=digest(asset),curves=geometry))


def expose(folder,doc,take):
    receipt=read(folder/'stored.json')
    bpy.context.view_layer.update()
    if (digest(bpy.data.filepath)!=receipt['sha'] or digest(folder/'setup.json')!=receipt['input']
          or receipt['curves']!=state(doc)):
        raise ValueError('Edited curve set changed on reopen')
    plan=read(take)
    output=take.parent
    for view,pose in plan['cameras'].items():
        target=output/(view+'.png')
        proof=target.with_suffix('.json')
        if proof.is_file() and read(proof)['spec']==digest(take) and read(proof)['sha']==digest(target):
            continue
        with render.shot(view,pose['size'][1],plan['take']['samples']) as s:
            cam=s.camera
            c=s.cycles
            r=s.render
            config=dict(eye=cam.name,camera_matrix=list(map(list,cam.matrix_world)),lens_mm=cam.data.lens,
                focus_m=cam.data.dof.focus_distance,gamma=s.view_settings.gamma,exposure=s.view_settings.exposure)
            w,h=pose['size']
            if (config!=pose['pose'] or r.resolution_percentage!=100 or r.resolution_x!=w or r.resolution_y!=h):
                raise ValueError('Wrong registered camera '+view+' '+str(config))
            r.use_border=r.use_crop_to_border=True
            x,y,t,u=plates.border(w,h,pose['box'])
            r.border_min_x,r.border_min_y=0.,0.
            r.border_max_x,r.border_max_y=t,u
            r.border_min_x,r.border_min_y=x,y
            r.image_settings.color_depth='16'
            r.image_settings.color_mode='RGB'
            c.seed=plan['take']['seed']
            c.use_adaptive_sampling=c.use_animated_seed=False
            c.use_denoising=True
            c.denoiser='OPENIMAGEDENOISE'
            tmp=output/'partial.png'
            scene.render(tmp)
            tmp.replace(target)
            write(proof,dict(sha=digest(target),spec=digest(take),model=receipt['sha'],samples=c.samples,
                     seed=c.seed,device=c.device,camera=cam.name))


if __name__=='__main__':
    folder=Path(sys.argv[sys.argv.index('--')+1])
    doc=read(folder/'setup.json')
    if (doc['worker']!=digest(__file__) or doc['render']!=digest(render.__file__)
            or doc['groom']!=digest(shaft_flow.__file__)):
        raise ValueError('Different exposure worker')
    if sys.argv[-1]=='create':
        create(folder,doc)
    else:
        expose(folder,doc,Path(sys.argv[-1]))
