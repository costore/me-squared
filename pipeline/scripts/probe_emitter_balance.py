"""Measure individual lens and corneal source contributions with additive Cycles passes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene
from scripts.common import CP,read,write,digest
from scripts.probe_relay import driver


def setup(config):
    if config['motion']:
        apply=driver(config)
        return lambda trial:apply(trial)
    def fixed(trial):
        if trial['params']!=[0,0.,0.,0.]:
            raise ValueError('Attempted to move an angle previously verified')
        return dict(settings=trial['params'],fixed=True,max_px=0.)
    return fixed


def measure(path):
    req=read(path/'spec.json')
    if req['source']!=digest(bpy.data.filepath):
        raise ValueError('Stale source for irradiance calibration')
    s=bpy.context.scene
    dev=scene.device()
    v=s.view_layers[0]
    info=setup(req)(req['trial'])
    if len(v.lightgroups) or s.use_nodes or s.camera.name!='Camera • reference':
        raise ValueError('Expected a clean capture scene')
    for name,label in req['sources'].items():
        v.lightgroups.add(name=name)
        if label=='WORLD':
            s.world.lightgroup=name
        elif label is not None:
            emitter=bpy.data.objects[label]
            if (emitter.type!='MESH' or emitter.hide_render or not emitter.get('measured_lens_reflection')
                    or not emitter.get('lighting_only')):
                raise ValueError('Invalid reflected source')
            emitter.lightgroup=name
    for obj in s.objects:
        if not obj.lightgroup and obj.type in {'MESH','CURVE','CURVES','LIGHT'}:
            obj.lightgroup='Fixed'
    s.cycles.samples=req['samples']
    s.cycles.seed=req['seed']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_animated_seed=False
    s.cycles.use_denoising=False
    v.cycles.use_denoising=False
    r=s.render
    if [r.resolution_x,r.resolution_y]!=req['size'] or r.resolution_percentage!=100:
        raise ValueError('A changed image plane cannot be used for this calibration')
    r.use_border=True
    r.use_crop_to_border=True
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=req['border']
    v.update_render_passes()
    v.update()
    s.use_nodes=True
    r.use_compositing=True
    t=s.node_tree
    t.nodes.clear()
    image=t.nodes.new('CompositorNodeRLayers')
    out=t.nodes.new('CompositorNodeOutputFile')
    out.base_path=str(path)
    out.format.file_format='OPEN_EXR'
    out.format.color_depth='16'
    out.format.color_mode='RGB'
    out.format.exr_codec='ZIP'
    out.file_slots.clear()
    layers=['Combined',*req['sources']]
    for layer in layers:
        key='Image' if layer=='Combined' else 'Combined_'+layer
        t.links.new(image.outputs[key],out.file_slots.new(layer+'_'))
    bpy.ops.render.render()
    images={}
    for layer in layers:
        target=path/(layer+'.exr')
        (path/(layer+'_%04d.exr'%s.frame_current)).replace(target)
        images[layer]=digest(target)
    write(path/'groups.json',dict(spec=digest(path/'spec.json'),device=dev,channels=images,placement=info,
          lens=s.camera.data.lens,matrix=[list(row) for row in s.camera.matrix_world],
          gamma=s.view_settings.gamma,exposure=s.view_settings.exposure,view=s.view_settings.view_transform))



def control(cfg):
    from scripts.probe_relay import lights
    base=setup(cfg)
    names=lights(read(Path(bpy.data.filepath).resolve().parent/'params.json'))
    sources={}
    for k in names:
        obj=bpy.data.objects[k]
        tree=obj.data.materials[0].node_tree
        socket=next(t for t in tree.nodes if t.type=='EMISSION')
        c=socket.inputs['Color']
        w=socket.inputs['Strength']
        if c.links or w.links or not names[k]['power']>0.:
            raise ValueError('Uncalibrated emission')
        sources[k]=(c,w,np.array(c.default_value[:3]),w.default_value)
    def apply(trial):
        cfg=trial['power']
        if set(cfg)!=set(sources):
            raise ValueError('Different source count during energy transfer')
        report=base(trial)
        error=[]
        for k,(c,w,hue,amount) in sources.items():
            scale=np.asarray(cfg[k])
            if not np.all((scale>=.29)&(scale<=2.18)):
                raise ValueError('Energy exceeds the calibration range')
            target=hue*scale
            gain=max(1.,float(target.max()))
            c.default_value=(*list(target/gain),1.)
            w.default_value=amount*gain
            check=np.asarray(c.default_value[:3])*w.default_value/amount
            error.append(np.max(abs(check-target)))
        if max(error)>5.e-6:
            raise ValueError('Panel spectrum verification failed')
        bpy.context.view_layer.update()
        report.update(spectra=len(sources),drift=max(error))
        return report
    return apply


if __name__=='__main__':
    from scripts import probe_relay as run
    op,where=sys.argv[sys.argv.index('--')+1:]
    path=Path(where).resolve()
    if op=='measure':
        measure(path)
    elif op=='study':
        run.study(path,control)
    elif op=='prepare':
        run.prepare(path,'emitter_balance',control)
    else:
        raise ValueError('Unknown emitter operation')
