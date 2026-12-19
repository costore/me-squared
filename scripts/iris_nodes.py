"""Apply the explicit iris annulus, optical relief and wet sclera to existing eye pivots."""
from math import radians
import bpy
from mathutils import Matrix
import numpy as np
from .common import CP,digest
from . import scene


def swap(node,path,space):
    image=bpy.data.images.load(str(path),check_existing=True)
    image.colorspace_settings.name=space
    old=node.image
    node.image=image
    if old and not old.users:
        bpy.data.images.remove(old)


def points(side,file):
    raw=bpy.data.objects['Iris.'+side]
    original=raw.data
    mat=original.materials[0]
    with np.load(file) as data:
        holder=scene.mesh('Iris surface',data['v']*.001,data['q'],
                 group='02 • Eyes',uv=data['uv'],material=mat)
    raw.data=holder.data
    bpy.data.objects.remove(holder,do_unlink=True)
    if not original.users:
        bpy.data.meshes.remove(original)
    raw.data.name=raw.name
    raw['detail']='Measured brown pigment. Explicit synthesized stroma surface and limbal relief.'
    raw['relief_source']=digest(file)


def prepare(params):
    handles=[]
    for side in 'RL':
        record=params['data'][side]
        root=CP/record['path']
        if any(digest(root/f)!=sha for f,sha in record['checksums'].items()):
            raise ValueError('Stromal data changed after optical test')
        points(side,root/'iridial.npz')
        eye=bpy.data.objects['Gaze.'+side]
        gain={}
        for region in ['iris','sclera']:
            options=params[region]
            m=bpy.data.materials[region.capitalize()+'.'+side]
            nodes=m.node_tree.nodes
            tex=next(n for n in nodes if n.type=='TEX_IMAGE')
            rough=nodes['Principled BSDF']
            rough.inputs['Specular IOR Level'].default_value=options['specular']
            factor=next(n for n in nodes if n.type=='VECT_MATH' and n.operation=='SCALE')
            socket=factor.inputs['Scale']
            gain[region]=(socket,socket.default_value)
            if region=='iris':
                swap(tex,root/'stroma.png','sRGB')
                tex.label='Brown stromal pigmentation'
                relief=nodes.new('ShaderNodeTexImage')
                relief.location=(-705,-314)
                relief.label='Crypts and collagen'
                swap(relief,root/'relief.png','Non-Color')
                bump=next(n for n in nodes if n.type=='BUMP')
                bump.inputs['Strength'].default_value=options['strength']
                bump.inputs['Distance'].default_value=options['bump']
                rough.inputs['Roughness'].default_value=options['surface']
                m.node_tree.links.new(relief.outputs[0],bump.inputs['Height'])
            else:
                swap(tex,root/'sclera.png','sRGB')
                tex.label='Limbal stroma and capillaries'
                rough.inputs['Subsurface Weight'].default_value=options['scatter']
                rough.inputs['Coat Weight'].default_value=options['coat_weight']
                rough.inputs['Roughness'].default_value=options['roughness']
        handles.append((eye,eye.matrix_world.copy(),gain))
    return handles


def adjust(handles,active):
    for j,(eye,m,gain) in enumerate(handles):
        eye.matrix_world=m@Matrix.Rotation(-radians(active['pitch_deg'][j]),4,'X')
        for key,(socket,base) in gain.items():
            socket.default_value=base*active[key][j]
    bpy.context.view_layer.update()


def install(params):
    adjust(prepare(params),params['active'])
