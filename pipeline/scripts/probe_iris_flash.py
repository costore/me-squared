"""Use one unconcealed rectangular or elliptical area light for each flash head."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import render,scene,studio,plates,diffuser_nodes,probe_studio_energy,probe_softbox
from scripts.common import digest,read,write
from scripts.publish import TITLES


def add(plan,name,gain):
    if gain<=0 or gain>8.:
        raise ValueError('Invalid energy factor')
    position,size,energy,shape=plan['panels'][name]
    o=scene.area(name,position,plan['focus'],size[0],energy*gain,plan['tint'],group=studio.LIGHTS)
    if o.name!=name:
        raise ValueError('Ambiguous emitter')
    o.data.shape='RECTANGLE' if shape=='SOFT' else shape
    o.data.size_y=size[1]
    if shape=='SOFT':
        diffuser_nodes.install(o,plan['profile'])
    if not (o.visible_glossy and o.visible_shadow and o.visible_diffuse and o.visible_transmission):
        raise ValueError('Emitter must influence all surfaces')
    return o


def start(plan):
    s=bpy.context.scene
    if (s.name!=TITLES[0] or s.get('version')!=plan['version'] or s.camera.name!='Portrait • front'
            or plan['blend']!=digest(bpy.data.filepath) or plan['nodes']!=digest(diffuser_nodes.__file__)
            or plan['capture']!=digest(__file__)
            or not bpy.data.scenes[TITLES[1]].view_layers[0].layer_collection.children[studio.LIGHTS].exclude):
        raise ValueError('Unexpected master')
    lamps={q.name:q for q in s.view_layers[0].objects if q.type=='LIGHT' and not q.hide_render}
    if set(lamps)!=set(plan['lamps'].values()):
        raise ValueError('Changed active lamps')
    return lamps


def border(s,bounds):
    r=s.render
    r.use_border=r.use_crop_to_border=True
    a,b,c,d=plates.border(r.resolution_x,r.resolution_y,bounds)
    r.border_min_x,r.border_min_y=0.,0.
    r.border_max_x,r.border_max_y=c,d
    r.border_min_x,r.border_min_y=a,b


def measure(doc):
    plan=read(doc)
    active=start(plan)
    root=doc.parent
    if plan['ocIO']!=digest(probe_softbox.__file__):
        raise ValueError('Unknown display calibration')
    with render.shot('eye',plan['size'],plan['spp']) as s:
        for label,name in plan['lamps'].items():
            active[name].name=label
        for k in plan['panels']:
            add(plan,k,1.)
        bpy.context.view_layer.update()
        cam=s.camera
        r=s.render
        view=s.view_settings
        c=s.cycles
        c.use_adaptive_sampling=c.use_animated_seed=False
        c.seed=plan['seed']
        border(s,plan['crop'])
        info=dict(eye=cam.name,version=s['version'],camera_matrix=[list(row) for row in cam.matrix_world],
            position_m=list(cam.location),lens_mm=cam.data.lens,focus_m=cam.data.dof.focus_distance,
            resolution=[r.resolution_x,r.resolution_y],exposure=view.exposure,gamma=view.gamma,
            look=view.look,film=view.view_transform)
        if info['gamma']!=1. or info['film']!='AgX':
            raise ValueError('Expected unclipped studio response')
        write(root/'camera.json',info)
        options=dict(grid=plan['grid'],looks=[view.look])
        write(root/'spec.json',dict(settings=options,input=digest(doc)))
        dither=r.dither_intensity
        probe_softbox.color(root,s,options)
        view.exposure=info['exposure']
        r.dither_intensity=dither
        probe_studio_energy.measure(doc)


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
