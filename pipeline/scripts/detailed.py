"""Last-stage physical refinements for the measured portrait."""
import bpy
import numpy as np


def windows(settings):
    from .optical_scene import reflection_cards,transmission_guard
    rows=settings['panels']
    cards=reflection_cards(rows)
    outputs=[]
    for index,(obj,opt) in enumerate(zip(cards,rows,strict=True)):
        original=list(obj.users_collection)
        for collection in original:
            collection.objects.unlink(obj)
        # Recovered reflections belong to the fitted camera only, like the area lights.
        bpy.data.collections['07 • Reference lights'].objects.link(obj)
        transmission_guard(obj)
        origin=np.array(opt['location'])
        normal=np.array([0.,-.091,.034])-origin
        normal/=np.linalg.norm(normal)
        a=np.cross(normal,[0.,0.,1.])
        a/=np.linalg.norm(a)
        b=np.cross(a,normal)
        c,s=np.cos(opt['tilt']),np.sin(opt['tilt'])
        raw=np.empty(3*len(obj.data.vertices),'f')
        obj.data.vertices.foreach_get('co',raw)
        uv=raw.reshape(-1,3)-origin
        pos=origin+np.outer(uv@a,c*a+s*b)+np.outer(uv@b,c*b-s*a)
        obj.data.vertices.foreach_set('co',np.ascontiguousarray(pos,'f').ravel())
        obj.data.update()
        m=obj.data.materials[0]
        m.name='Window incidence %02d'%index
        obj.name='Window bank • %02d'%index
        obj['measured_lens_reflection']=True
        obj['suggested_by']=['coated front','coated rear','cornea'][opt['interface']]
        emitter=next(n for n in m.node_tree.nodes if n.type=='EMISSION')
        outputs.append(emitter.inputs['Strength'])
    material=bpy.data.materials['AR • optical polymer']
    layer=next(n for n in material.node_tree.nodes if n.bl_idname=='ShaderNodeBsdfAnisotropic')
    layer.inputs['Roughness'].default_value=settings['roughness']
    return outputs


def install(config,folder):
    if config.get('tips'):
        from .ear_hook import install as fit_hook
        fit_hook(config['tips'])
    if config.get('saddle'):
        from .saddle import install as fit_pads
        fit_pads(config['saddle'],folder)
    if config.get('window'):
        windows(config['window'])
    if config.get('stroma'):
        from .iris_nodes import install as apply_iris
        apply_iris(config['stroma'])
    if config.get('lake'):
        from .duct import install as embed
        embed(config['lake'],folder)
    if config.get('angular') and 'use_light_tree' in config:
        bpy.context.scene.cycles.use_light_tree=config['use_light_tree']
    for aperture in config.get('angular',[]):
        lamp=bpy.data.objects['Recovered • %02d'%aperture['index']]
        if lamp.type!='LIGHT' or lamp.data.type!='AREA' or not 0.<aperture['value']<=np.pi:
            raise ValueError('Invalid recovered downlight')
        lamp.data.spread=aperture['value']
    if config.get('optics'):
        from .fibre_optics import install as apply_optics
        apply_optics(config['optics'],folder)
