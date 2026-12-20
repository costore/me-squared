"""Bend the original metal arms, maintaining the facial and auricular contact locations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene,revision
from scripts.common import read,write,digest,CP
from scripts.standoff import factor,offset,OPT


def edit_setup(config):
    from scripts.spectacle_shadow import components
    s=bpy.context.scene
    data=config['geometry']
    cam=np.asarray(s.camera.matrix_world.translation)@scene.BASIS*1000.
    if np.linalg.norm(cam-data['eye'])>.0005:
        raise ValueError('Displaced reference camera')
    original={}
    for name in components():
        obj=bpy.data.objects[name]
        if obj.hide_render or not np.allclose(np.asarray(obj.matrix_world),np.eye(4),atol=1.e-7):
            raise ValueError('Frame is not in the measured coordinates '+name)
        a=np.empty(len(obj.data.vertices)*3,'f')
        obj.data.vertices.foreach_get('co',a)
        p=a.reshape(-1,3).astype('d')@scene.BASIS*1000.
        n=OPT['transition'] if name.startswith('Temple.') else data['supports']
        original[name]=(obj,p,factor(name,len(p),n))
    def apply(step):
        changes={}
        for name,(obj,points,weight) in original.items():
            if weight.max()==0.:
                continue
            out=offset(points,cam,step,data['depth'],weight)
            value=scene.world(out).astype('f').ravel()
            obj.data.vertices.foreach_set('co',value)
            obj.data.update()
            copied=np.empty_like(value)
            obj.data.vertices.foreach_get('co',copied)
            if not np.array_equal(copied,value):
                raise ValueError('Blender frame vertex round-trip failed')
            rays=copied.reshape(-1,3)@scene.BASIS*1000.-cam
            def unit(a):
                return a/np.linalg.norm(a,axis=1,keepdims=True)
            error=np.linalg.norm(unit(points-cam)-unit(rays),axis=1)*data['focal']
            if error.max()>OPT['angle_tolerance'] or not np.array_equal(out[weight==0.],points[weight==0.]):
                raise ValueError('The optical support changed outside the calibrated section')
            changes[name]=dict(points=len(out),max_px=error.max(),max_mm=np.linalg.norm(out-points,axis=1).max())
        bpy.context.view_layer.update()
        return dict(step=step,details=changes,max_px=max(w['max_px'] for w in changes.values()))
    return apply


def study(lab):
    file=lab/'plan.json'
    spec=read(file)
    if spec['model']!=digest(bpy.data.filepath):
        raise ValueError('Another frame model loaded')
    s=bpy.context.scene
    dev=scene.device()
    r=s.render
    if [r.resolution_x,r.resolution_y]!=spec['resolution'] or r.resolution_percentage!=100:
        raise ValueError('Expected native camera coordinates')
    s.cycles.samples=spec['samples']
    s.cycles.seed=spec['seed']
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    r.image_settings.color_depth='16'
    r.use_persistent_data=True
    r.use_border=True
    r.use_crop_to_border=False
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=spec['border']
    control=edit_setup(spec)
    measured=[]
    for i,step in enumerate(spec['trials']):
        dest=lab/f'{i:03d}.png'
        meta=dest.with_suffix('.json')
        if not dest.is_file():
            audit=control(step)
            temp=dest.with_suffix('.partial.png')
            scene.render(temp)
            write(meta,dict(number=i,geometry=audit,device=dev,sha=digest(temp),plan=digest(file),
                 lens=s.camera.data.lens,position=[list(v) for v in s.camera.matrix_world]))
            temp.replace(dest)
        r0=read(meta)
        if r0['plan']!=digest(file) or r0['sha']!=digest(dest) or r0['geometry']['step']!=step:
            raise ValueError('Unrecognised frame proof')
        measured.append(r0)
    write(lab/'series.json',measured)


def prepare(dst):
    src=Path(bpy.data.filepath).resolve().parent
    req=revision.request(src,dst)
    cfg=read(dst/'params.json')
    spec=cfg['native']['standoff']
    s=bpy.context.scene
    if s['version']!=src.name or cfg['inherited'][-1]!=read(src/'params.json')['native']:
        raise ValueError('Source of measured frame is stale')
    audit=edit_setup(spec)(spec['step'])
    from scripts.trace_reflection import index
    audit['contacts']={}
    for side in 'RL':
        wire=index(bpy.data.objects['Pad arm.'+side],True)
        audit['contacts'][side]=[len(wire.overlap(index(bpy.data.objects[k+'.'+side],True)))
                                 for k in ('Lens','Eyewire','Pad socket','Inner bevel')]
    if digest(dst/'optics.npz')!=spec['guides']:
        raise ValueError('Changed optical support')
    bpy.context.preferences.filepaths.save_version=0
    s['version']=dst.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=req,sha=digest(dst/'portrait.blend'),
                 operations=['standoff'],statistics=audit))


if __name__=='__main__':
    op,area=sys.argv[sys.argv.index('--')+1:]
    {'study':study,'prepare':prepare}[op](Path(area).resolve())
