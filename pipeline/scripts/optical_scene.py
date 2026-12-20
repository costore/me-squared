"""Editable studio bounce cards and thin wet surfaces for the lens / eye study."""
import bpy
import numpy as np
from . import scene


def reflection_cards(cards):
    objects=[]
    group='09 • Reflection cards'
    for j,card in enumerate(cards):
        center=np.array(card['location'])
        normal=np.array([.0,-.091,.034])-center
        normal/=np.linalg.norm(normal)
        side=np.cross(normal,[0.,0.,1.])
        side/=np.linalg.norm(side)
        up=np.cross(side,normal)
        width,height=card['size']
        nx,ny=card['panes']
        gap=card['mullion']
        vertices=[]
        quads=[]
        for row in range(ny):
            for col in range(nx):
                a,b=(col/nx-.5+gap/nx,(col+1)/nx-.5-gap/nx)
                c,d=(row/ny-.5+gap/ny,(row+1)/ny-.5-gap/ny)
                offset=len(vertices)
                vertices.extend(center+side*u*width+up*v*height for u,v in ((a,c),(b,c),(b,d),(a,d)))
                quads.append([offset,offset+3,offset+2,offset+1])
        m=bpy.data.materials.new('Glint source %02d'%j)
        m.use_nodes=True
        m.cycles.emission_sampling='NONE'
        tree=m.node_tree
        tree.nodes.clear()
        luminous=tree.nodes.new('ShaderNodeEmission')
        luminous.inputs['Color'].default_value=(*card['color'],1.)
        luminous.inputs['Strength'].default_value=card['radiance']
        output=tree.nodes.new('ShaderNodeOutputMaterial')
        output.location.x=245
        tree.links.new(luminous.outputs[0],output.inputs['Surface'])
        item=scene.mesh('Glazing • %02d'%j,vertices,quads,group,material=m,smooth=False)
        item['lighting_only']=True
        item['description']='Off-camera studio source for specular paths. Disable to remove its reflections.'
        item.visible_camera=False
        item.visible_diffuse=False
        item.visible_transmission=False
        item.visible_volume_scatter=False
        item.visible_shadow=False
        item.visible_glossy=True
        item.display_type='WIRE'
        item.hide_select=True
        item.hide_viewport=True
        objects.append(item)
    return objects


def finish(cfg,folder):
    settings=cfg['optical_scene']
    if settings.get('cards'):
        cards=reflection_cards(settings['cards'])
        if settings.get('through_lens'):
            for obj in cards:
                transmission_guard(obj)
            bpy.context.scene.cycles.max_bounces=9
            bpy.context.scene.cycles.transmission_bounces=8
    if settings.get('elliptic'):
        for ob in bpy.data.collections['07 • Reference lights'].objects:
            if ob.name.startswith('Eyelight'):
                ob.data.shape='ELLIPSE'
    if settings.get('hdri'):
        from .room import install as room
        room(settings['hdri'])
    if settings.get('bevel'):
        from .bevel import install as fit_bevel
        fit_bevel(folder,settings['bevel'],cfg['glasses']['rim'])
    if settings.get('meniscus'):
        from .eyelid import install
        install(folder,settings['meniscus'])
    for key,color in settings.get('color_gain',{}).items():
        tint_tissue(bpy.data.materials[key],color)
    cornea=bpy.data.materials['Cornea • 1.376']
    shader=next(n for n in cornea.node_tree.nodes if n.type=='BSDF_GLASS')
    shader.inputs['Roughness'].default_value=settings['cornea_roughness']
    for side in ('R','L'):
        if side in settings.get('axis_shift_rad',{}):
            from mathutils import Matrix
            obj=bpy.data.objects['Gaze.'+side]
            yaw,pitch=settings['axis_shift_rad'][side]
            obj.matrix_world=obj.matrix_world @ Matrix.Rotation(float(yaw),4,'Y') @ Matrix.Rotation(float(-pitch),4,'X')
        if side in settings.get('iris_gain',{}):
            nodes=bpy.data.materials['Iris.'+side].node_tree.nodes
            gain=next(n for n in nodes if n.type=='VECT_MATH' and n.operation=='SCALE')
            gain.inputs['Scale'].default_value*=settings['iris_gain'][side]
        sclera=bpy.data.materials['Sclera.'+side].node_tree.nodes['Principled BSDF']
        sclera.inputs['Coat Weight'].default_value=settings['wetness']
        sclera.inputs['Coat Roughness'].default_value=.128
        sclera.inputs['Specular IOR Level'].default_value=settings['sclera_gloss']
    if cfg.get('final_finish') or settings.get('shaft'):
        from .finishing import install as finish_materials
        finish_materials(settings,folder)


def transmission_guard(item):
    """Allow a corneal reflection to return through both refracting boundaries."""
    item.visible_transmission=True
    mat=item.data.materials[0]
    tree=mat.node_tree
    n=tree.nodes
    connect=tree.links.new
    emission=next(node for node in n if node.type=='EMISSION')
    out=next(node for node in n if node.type=='OUTPUT_MATERIAL')
    out.location=(670,20)
    emission.location=(150,86)
    path=n.new('ShaderNodeLightPath')
    path.name='Path'
    path.location=(-770,230)
    gate=n.new('ShaderNodeMath')
    gate.operation='LESS_THAN'
    gate.name='Through both lenses'
    gate.location=(-510,207)
    gate.inputs[1].default_value=4.5
    connect(path.outputs['Ray Depth'],gate.inputs[0])
    combine=n.new('ShaderNodeMath')
    combine.operation='MULTIPLY'
    combine.location=(-177,324)
    connect(gate.outputs[0],combine.inputs[0])
    connect(path.outputs['Is Transmission Ray'],combine.inputs[1])
    mix=n.new('ShaderNodeMixShader')
    mix.location=(417,28)
    transparent=n.new('ShaderNodeBsdfTransparent')
    transparent.location=(150,-140)
    connect(combine.outputs[0],mix.inputs[0])
    connect(emission.outputs[0],mix.inputs[1])
    connect(transparent.outputs[0],mix.inputs[2])
    connect(mix.outputs[0],out.inputs['Surface'])


def tint_tissue(material,color):
    tree=material.node_tree
    skin=tree.nodes['Principled BSDF']
    input=skin.inputs['Base Color']
    incoming=input.links[0].from_socket
    node=tree.nodes.new('ShaderNodeVectorMath')
    node.name=node.label='Individual tissue tint'
    node.operation='MULTIPLY'
    node.location=(-64,245)
    skin.location.x=185
    tree.nodes['Material Output'].location.x=577
    node.inputs[1].default_value=color
    tree.links.new(incoming,node.inputs[0])
    tree.links.new(node.outputs[0],input)
