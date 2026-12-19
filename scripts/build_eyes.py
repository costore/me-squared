"""An optical globe fitted to each socket, a recessed iris and transparent cornea."""
import bpy
from mathutils import Matrix,Vector
import numpy as np
from . import scene
from .common import CP,TEX,read
from .face_model import load

GROUP='02 • Eyes'


def glass(name,ior,roughness,clear=0.,color=(1.,1.,1.)):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    m.diffuse_color=(*color,.08)
    n=m.node_tree.nodes
    n.clear()
    link=m.node_tree.links.new
    t=n.new('ShaderNodeBsdfTransparent')
    t.location=(-175,-130)
    g=n.new('ShaderNodeBsdfGlass')
    g.location=(-175,80)
    g.inputs['Color'].default_value=(*color,1)
    g.inputs['Roughness'].default_value=roughness
    g.inputs['IOR'].default_value=ior
    # A shadow-ray approximation for refractive caustics in path tracing.
    path=n.new('ShaderNodeLightPath')
    path.location=(-640,480)
    strength=n.new('ShaderNodeMath')
    strength.operation='MAXIMUM'
    strength.inputs[1].default_value=clear
    strength.location=(-295,350)
    link(path.outputs['Is Shadow Ray'],strength.inputs[0])
    mix=n.new('ShaderNodeMixShader')
    mix.location=(120,70)
    link(strength.outputs[0],mix.inputs[0])
    link(g.outputs[0],mix.inputs[1])
    link(t.outputs[0],mix.inputs[2])
    end=n.new('ShaderNodeOutputMaterial')
    end.location=(360,70)
    link(mix.outputs[0],end.inputs['Surface'])
    return m


def pigmented(name,image,rough,spec,brightness=1.,bump=0.):
    m=scene.simple(name,(.30,.23,.18),rough,spec)
    n=m.node_tree.nodes
    link=m.node_tree.links.new
    b=n.get('Principled BSDF')
    tex=n.new('ShaderNodeTexImage')
    tex.location=(-650,140)
    tex.image=bpy.data.images.load(str(TEX/image),check_existing=True)
    mix=n.new('ShaderNodeVectorMath')
    mix.operation='SCALE'
    mix.inputs['Scale'].default_value=brightness
    mix.location=(-310,215)
    link(tex.outputs['Color'],mix.inputs[0])
    link(mix.outputs[0],b.inputs['Base Color'])
    if bump>0:
        relief=n.new('ShaderNodeBump')
        relief.inputs['Strength'].default_value=.22
        relief.inputs['Distance'].default_value=bump
        relief.location=(-300,-125)
        link(tex.outputs['Color'],relief.inputs['Height'])
        link(relief.outputs[0],b.inputs['Normal'])
    return m


def ring_faces(rows,sectors):
    a=np.arange((rows-1)*sectors)
    b=a+1-(a%sectors==sectors-1)*sectors
    return np.column_stack([a,a+sectors,b+sectors,b]).astype('i')


def lathe(parent,name,r,z,radius,mat,sectors=144):
    """Revolve a measured or optical meridian. Units mm in the local gaze frame."""
    angle=2*np.pi*np.arange(sectors)/sectors
    r=np.broadcast_to(r,np.shape(z))[:,None]
    v=np.stack([r*np.cos(angle),r*np.sin(angle),np.broadcast_to(z[:,None],(len(z),sectors))],2)
    v=v.reshape(-1,3)
    uv=.5+v[:,:2]/(2*radius)
    f=ring_faces(len(z),sectors)
    obj=scene.mesh(name,v*.001,f,GROUP,uv=uv[f],material=mat)
    obj.parent=parent
    return obj


def eyes(v,options=None):
    config=dict(sclera=.45,iris=.65,tear_clear=.65,cornea_clear=0.)
    config.update(options or {})
    iris_specs=read(CP/'06_features/fit.json')['eyes']
    wet=glass('Cornea • 1.376',1.376,.029,config['cornea_clear'])
    tear=glass('Tear meniscus',1.336,.085,config['tear_clear'])
    dark=scene.simple('Pupil • aperture',(.00047,.00025,.00024),.82,.0)
    arms=[]
    m=load()
    for k,fit in enumerate(iris_specs):
        side=fit['side']
        pivot=scene.link('Gaze.'+side,group=GROUP)
        pivot.empty_display_type='PLAIN_AXES'
        pivot.empty_display_size=.008
        z=np.array(fit['axis'])
        x=np.cross([0.,1.,0.],z)
        x=x/np.linalg.norm(x)
        basis=np.column_stack([x,np.cross(z,x),z])
        pose=Matrix((scene.BASIS@basis).tolist()).to_4x4()
        pose.translation=Vector(scene.world(fit['center']))
        pivot.matrix_world=pose
        arms.append(pivot)
        R=fit['radius']
        iris=fit['iris']
        pupil=fit['pupil']
        z0=np.sqrt(R**2-iris**2)
        sclera=pigmented('Sclera.'+side,'sclera_'+side+'.png',.235,.36,config['sclera'])
        p=sclera.node_tree.nodes['Principled BSDF']
        p.inputs['Coat Weight'].default_value=.20
        p.inputs['Coat Roughness'].default_value=.09
        p.inputs['Subsurface Weight'].default_value=.14
        p.inputs['Subsurface Scale'].default_value=.00058
        ir=pigmented('Iris.'+side,'iris_'+side+'.png',.56,.08,config['iris'],.00028)
        # The iris is behind a clear meniscus. The limbal rim overlaps both
        # shells slightly to avoid a pinhole at grazing incidence.
        t=np.linspace(np.arcsin(iris*.989/R),np.pi-.001,80)
        lathe(pivot,'Sclera.'+side,R*np.sin(t),R*np.cos(t),R,sclera)
        r=np.linspace(pupil*.96,iris*1.035,34)
        h=z0-.19-.34*(1-r/iris)**2+.028*np.sin(11*r)
        lathe(pivot,'Iris.'+side,r,h,iris*1.035,ir)
        r=np.linspace(.00005,pupil*1.07,10)
        lathe(pivot,'Pupil.'+side,r,z0-.76+.344*(r/pupil)**2,pupil*1.1,dark)
        r=np.linspace(.00004,iris*1.014,43)
        rc=7.91
        cap=np.sqrt(rc**2-r**2)-np.sqrt(rc**2-iris**2)+z0+.030
        lathe(pivot,'Cornea.'+side,r,cap,iris*1.02,wet)
        start,end=(24855,25018) if k==0 else (24692,24855)
        f=m.faces[start:end]
        ids,inverse=np.unique(f,return_inverse=True)
        obj=scene.mesh('Tear line.'+side,scene.world(v[ids]),inverse.reshape(f.shape),GROUP,material=tear)
        scene.subd(obj,1,2)
    return arms


def caruncle(v,side):
    """Wet tissue ruled between the actual nasal ends of the fitted lid margins."""
    idx=1507 if side==0 else 3721
    label='R' if side==0 else 'L'
    lower=v[idx+16:idx+22]
    upper=v[idx+21:idx+27][::-1]
    # Sample the registered medial canthus from just inside the eye to
    # the inner corner. Arc length prevents a fold on the taper.
    t=np.linspace(.015,.965,24)
    def path(p):
        d=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        return np.column_stack([np.interp(t,d/d[-1],p[:,k]) for k in range(3)])
    lo,hi=path(lower),path(upper)
    a=np.linspace(-.05,1.05,14)[None,:,None]
    points=lo[:,None,:]+(hi-lo)[:,None,:]*a
    # The lacrimal lake is behind the eyelid. Two tiny folds soften
    # the transition to the recessed corner of the conjunctiva.
    w=t[:,None]
    h=a[0,:,0][None,:]
    swell=np.exp(-((w-.48)/.27)**2-((h-.48)/.34)**2)
    points[:,:,2]-=.34+.54*(1.-w)**3-.35*swell
    points[:,:,2]+=.052*np.sin(w*22.+3*h)*swell
    points[:,:,1]+=.03*np.sin(13*w)*swell
    ids=np.arange(t.size*h.size).reshape(t.size,h.size)
    q=np.stack([ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:]],2).reshape(-1,4)
    if side:
        q=q[:,::-1]
    mat=scene.simple('Lacrimal lake.'+label,(.237,.074,.055),.257,.41)
    b=mat.node_tree.nodes.get('Principled BSDF')
    b.inputs['Subsurface Weight'].default_value=.26
    b.inputs['Subsurface Scale'].default_value=.00043
    b.inputs['Coat Weight'].default_value=.64
    b.inputs['Coat Roughness'].default_value=.082
    obj=scene.mesh('Medial canthus.'+label,scene.world(points.reshape(-1,3)),q,GROUP,material=mat)
    scene.subd(obj,1)
    return obj
