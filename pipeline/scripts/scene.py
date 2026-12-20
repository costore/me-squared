"""Blender helpers. Unit length is a metre. Default output is an uncomposited Cycles frame."""
import os
import bpy
from mathutils import Vector, Matrix
from pathlib import Path
import numpy as np
from .common import CONFIG, CP, REPORT, read
from .face_model import load, atlas, COUNT_SKIN, SKIN_END

BASIS = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])


def world(xyz):
    return np.asarray(xyz) @ BASIS.T * .001


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene
    sc.unit_settings.system='METRIC'
    sc.unit_settings.scale_length=1
    sc.render.engine='CYCLES'
    sc.render.image_settings.file_format='PNG'
    sc.render.image_settings.color_mode='RGB'
    sc.render.image_settings.color_depth='8'
    sc.view_settings.view_transform='Standard'
    sc.view_settings.look='None'
    sc.render.resolution_percentage=100
    bpy.context.preferences.filepaths.save_version=0
    return sc


def collection(name):
    if name not in bpy.data.collections:
        c=bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    return bpy.data.collections[name]


def link(name, data=None, group='01 • Face'):
    obj=bpy.data.objects.new(name,data)
    collection(group).objects.link(obj)
    return obj


def mesh(name,verts,polygons,group='01 • Face',uv=None,material=None,smooth=True):
    m=bpy.data.meshes.new(name)
    obj=link(name,m,group)
    if isinstance(polygons,np.ndarray) and polygons.ndim==2 and polygons.shape[1]==4:
        keep=polygons[:,2]!=polygons[:,3]
        fs=[list(f) if k else list(f[:3]) for k,f in zip(keep,polygons)]
        if uv is not None:
            uv=np.asarray(uv).reshape(-1,4,2)
            mask=np.ones(uv.shape[:2],bool)
            mask[:,3]=keep
            uv=uv[mask]
    else:
        fs=polygons
    m.from_pydata(np.asarray(verts).tolist(),[],fs)
    if smooth:
        m.polygons.foreach_set("use_smooth",np.ones(len(m.polygons),bool))
    if uv is not None:
        layer=m.uv_layers.new(name='Portrait')
        layer.data.foreach_set('uv',np.ascontiguousarray(uv,dtype='f').ravel())
    if material:
        m.materials.append(material)
    m.update()
    return obj


def head_mesh(v,name='Face • registered',material=None):
    m=load()
    faces=m.faces[:SKIN_END]
    return mesh(name,world(v[:COUNT_SKIN]),faces,uv=atlas(m.uv[:SKIN_END]),material=material)


def subd(obj,level=1,render=None):
    mod=obj.modifiers.new('Limit surface','SUBSURF')
    mod.levels=level
    mod.render_levels=level if render is None else render
    mod.uv_smooth='PRESERVE_BOUNDARIES'
    mod.show_only_control_edges=True
    return mod


def simple(name,color,rough=.48,spec=.32,metal=0.):
    material=bpy.data.materials.new(name)
    material.use_nodes=True
    material.diffuse_color=(*color,1)
    p=material.node_tree.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value=(*color,1)
    p.inputs['Roughness'].default_value=rough
    p.inputs['Specular IOR Level'].default_value=spec
    p.inputs['Metallic'].default_value=metal
    return material


def camera_from_fit(d):
    data=bpy.data.cameras.new('Recovered perspective')
    obj=link('Camera • reference',data,'06 • Cameras')
    data.sensor_fit='HORIZONTAL'
    data.sensor_width=36.
    data.lens=d['focal_px']*36./d['width']
    data.clip_start=.008
    data.clip_end=30.
    mat=Matrix((BASIS@np.array(d['rotation']).T).tolist()).to_4x4()
    mat.translation=Vector(world(d['origin_mm']))
    obj.matrix_world=mat
    sc=bpy.context.scene
    sc.camera=obj
    sc.render.resolution_x=d['width']
    sc.render.resolution_y=d['height']
    return obj


def point_at(obj,focus):
    obj.rotation_euler=(Vector(focus)-obj.location).to_track_quat('-Z','Y').to_euler()


def area(name,where,focus,size,energy,color=(1.,1.,1.),group='07 • Reference lights'):
    data=bpy.data.lights.new(name,'AREA')
    obj=link(name,data,group)
    obj.location=where
    point_at(obj,focus)
    data.shape='DISK'
    data.energy=energy
    data.size=size
    data.color=color
    return obj


def environment(power=.25,background=(.26,.23,.207)):
    sc=bpy.context.scene
    w=bpy.data.worlds.new('Seamless backdrop')
    w.use_nodes=True
    sc.world=w
    n=w.node_tree.nodes
    n.clear()
    path=n.new('ShaderNodeLightPath')
    path.location=(-500,-40)
    ambient=n.new('ShaderNodeBackground')
    ambient.location=(-240,200)
    ambient.name='Ambient'
    ambient.inputs[0].default_value=(1.,.97,.948,1.)
    ambient.inputs[1].default_value=power
    bg=n.new('ShaderNodeBackground')
    bg.location=(-240,-140)
    bg.name='Backdrop'
    bg.inputs[0].default_value=(*background,1.)
    mix=n.new('ShaderNodeMixShader')
    mix.location=(40,120)
    end=n.new('ShaderNodeOutputWorld')
    end.location=(260,120)
    for output,sock in [(path.outputs['Is Camera Ray'],mix.inputs[0]),
                        (ambient.outputs[0],mix.inputs[1]),(bg.outputs[0],mix.inputs[2]),
                        (mix.outputs[0],end.inputs[0])]:
        w.node_tree.links.new(output,sock)


def ref_light(values=None):
    cfg=dict(key=13.,fill=2.7,bounce=.21,scale=.53,key_x=-.115,key_y=-.525,
             key_z=.765,edge=1.4)
    cfg.update(values or {})
    focus=(0,-.07,.01)
    if 'calibrated' in cfg:
        environment(.0)
        for i,d in enumerate(cfg['calibrated']):
            if d['position'] is None:
                node=bpy.context.scene.world.node_tree.nodes['Ambient']
                node.inputs[0].default_value=(*d['color'],1.)
                node.inputs[1].default_value=d['energy']
            else:
                lamp=area('Recovered • %02d'%i,d['position'],d['target'],d['diameter'],d['energy'],d['color'])
                lamp.visible_transmission=bool(cfg.get('show_lamps',False))
        return cfg
    environment(cfg['bounce'])
    area('Overhead', (cfg['key_x'],cfg['key_y'],cfg['key_z']),focus,cfg['scale'],cfg['key'],
         (1.,.915,.81))
    area('Fill',(-.52,-.56,.145),focus,.67,cfg['fill'],(1.,.973,.94))
    area('Edge',(.43,-.32,.42),focus,.46,cfg['edge'],(1.,.92,.88))
    return cfg


def device():
    want=os.getenv('PORTRAIT_DEVICE',read(REPORT/'environment.json')['render']['cycles'])
    sc=bpy.context.scene
    sc.cycles.device='CPU'
    if want.upper()=='HIP':
        try:
            prefs=bpy.context.preferences.addons['cycles'].preferences
            prefs.compute_device_type='HIP'
            prefs.refresh_devices()
            for d in prefs.devices:
                d.use=d.type=='HIP'
            if any(d.use and d.type=='HIP' for d in prefs.devices):
                sc.cycles.device='GPU'
        except Exception as e:
            print('HIP unavailable, CPU fallback:', e)
    print('Cycles device',sc.cycles.device,flush=True)
    return sc.cycles.device


def quality(samples,noise=.03,denoise=True):
    sc=bpy.context.scene
    c=sc.cycles
    c.samples=int(samples)
    c.use_adaptive_sampling=True
    c.adaptive_threshold=noise
    c.adaptive_min_samples=min(8,max(2,int(samples)//4))
    c.use_denoising=denoise
    c.denoiser='OPENIMAGEDENOISE'
    c.max_bounces=6
    c.diffuse_bounces=2
    c.glossy_bounces=3
    c.transparent_max_bounces=12
    c.transmission_bounces=6
    c.sample_clamp_indirect=5.
    c.seed=CONFIG['seed']
    sc.render.film_transparent=False
    sc.render.use_file_extension=True


def save(path,pack=True):
    if pack:
        bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(path).absolute()),compress=True)


def render(path):
    s=bpy.context.scene
    s.render.filepath=str(Path(path).absolute())
    bpy.ops.render.render(write_still=True)


def catchlights(lamps,group='07 • Reference lights'):
    for i,(pos,width,height,power,*flags) in enumerate(lamps):
        light=area('Eyelight • %02d'%i,pos,(0.,-.09,.033),width,power,(.89,.958,1.),group=group)
        light.data.shape='RECTANGLE'
        light.data.size_y=height
        if flags and flags[0]:
            light.visible_diffuse=False
            light.visible_glossy=True
            light.visible_transmission=True
