"""Rim and meniscus modelling from traced, calibrated optical-frame outlines."""
import numpy as np
from . import scene
from .build_eyes import ring_faces,glass
from .common import CP, read

GROUP='05 • Spectacles'


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-12)


def sweep(name,points,width,thickness,mat,closed=False,count=14,axis=(0.,0.,1.)):
    p=np.asarray(points)
    if closed:
        tangent=unit(np.roll(p,-1,axis=0)-np.roll(p,1,axis=0))
    else:
        tangent=unit(np.gradient(p,axis=0))
    # Planar rims follow the optical plane. Temples use a parallel transported
    # normal to avoid twists where the centre line slopes down behind an ear.
    u=unit(np.cross(tangent,axis))
    if not closed:
        for i in range(1,len(u)):
            u[i]=unit(u[i-1]-tangent[i]*np.dot(u[i-1],tangent[i]))
    w=np.cross(tangent,u)
    t=np.arange(count)*(2*np.pi/count)
    width=np.broadcast_to(width,(len(p),))
    thickness=np.broadcast_to(thickness,(len(p),))
    pos=p[:,None,:]+np.cos(t)[None,:,None]*width[:,None,None]*u[:,None,:]
    pos+=np.sin(t)[None,:,None]*thickness[:,None,None]*w[:,None,:]
    f=ring_faces(len(p)+int(closed),count)[:,::-1]%(len(p)*count)
    obj=scene.mesh(name,scene.world(pos.reshape(-1,3)),f,GROUP,material=mat)
    if not closed:
        # Rounded end caps lie flush against adjacent metal parts.
        m=obj.data
        import bmesh
        bm=bmesh.new()
        bm.from_mesh(m)
        bmesh.ops.holes_fill(bm,edges=[e for e in bm.edges if e.is_boundary],sides=0)
        bm.to_mesh(m)
        bm.free()
    return obj


def lens(name,shells,material):
    front,back=shells
    n,sections=front.shape[:2]
    v=np.concatenate([front,back[::-1]],axis=0).reshape(-1,3)
    q=ring_faces(n*2,sections)
    if np.cross(v[q[0,1]]-v[q[0,0]],v[q[0,3]]-v[q[0,0]])[2]<0:
        q=q[:,::-1]
    fs=list(q.tolist())
    caps=[np.arange(sections),np.arange(len(v)-sections,len(v))]
    for j,a in enumerate(caps):
        normal=np.cross(v[a[1]]-v[a[0]],v[a[2]]-v[a[0]])[2]
        fs.append(a.tolist() if (normal>0)==(j==0) else a[::-1].tolist())
    return scene.mesh(name,scene.world(v),fs,GROUP,material=material)


def coated_lens(reflectance):
    # A separate Fresnel reflection lobe allows a low-reflectance coating
    # without mixing different transmitted directions at the two interfaces.
    m=glass('AR • optical polymer',1.475,.005,0.)
    n=m.node_tree.nodes
    link=m.node_tree.links.new
    old=next(x for x in n if x.bl_idname=='ShaderNodeBsdfGlass')
    target=old.outputs[0].links[0].to_socket
    n.remove(old)
    trans=n.new('ShaderNodeBsdfRefraction')
    trans.name='Clear polymer'
    trans.location=(-545,50)
    trans.inputs['IOR'].default_value=1.475
    trans.inputs['Roughness'].default_value=.003
    trans.inputs['Color'].default_value=(.991,.994,.990,1)
    reflect=n.new('ShaderNodeBsdfAnisotropic')
    reflect.location=(-545,-202)
    reflect.inputs['Roughness'].default_value=.032
    reflect.inputs['Color'].default_value=(.8,.89,1.,1.)
    fresnel=n.new('ShaderNodeFresnel')
    fresnel.inputs['IOR'].default_value=1.475
    fresnel.location=(-953,212)
    gain=n.new('ShaderNodeMath')
    gain.name='AR reflectance'
    gain.operation='MULTIPLY'
    gain.inputs[1].default_value=reflectance
    gain.location=(-734,207)
    link(fresnel.outputs[0],gain.inputs[0])
    mix=n.new('ShaderNodeMixShader')
    mix.location=(-218,102)
    link(gain.outputs[0],mix.inputs[0])
    link(trans.outputs[0],mix.inputs[1])
    link(reflect.outputs[0],mix.inputs[2])
    link(mix.outputs[0],target)
    return m


def glasses(options=None,fit_path=None):
    col=scene.collection(GROUP)
    if not read(CP/'06_features/fit.json')['glasses']:
        col.hide_render=True
        return col
    cfg=dict(reflectance=.08,rim=1.,rim_roughness=.22)
    cfg.update(options or {})
    data=np.load(fit_path if fit_path and fit_path.exists() else CP/'06_features/glasses.npz')
    precision='radii' in data
    paint=scene.simple('Black plum lacquer',(.021,.011,.014),cfg['rim_roughness'],.43,.78)
    b=paint.node_tree.nodes['Principled BSDF']
    if precision:
        b.inputs['Base Color'].default_value=(.0095,.0028,.004,1)
        b.inputs['Metallic'].default_value=.86
    b.inputs['Coat Weight'].default_value=.31
    b.inputs['Coat Roughness'].default_value=.13
    rubber=scene.simple('Acetate',(.012,.008,.009),.31,.41,.1)
    steel=scene.simple('Gunmetal',(.132,.116,.098),.19,.48,.91)
    optic=coated_lens(cfg['reflectance'])
    resin=scene.simple('Silicone nose pad',(.53,.44,.36),.23,.40)
    rb=resin.node_tree.nodes['Principled BSDF']
    rb.inputs['Transmission Weight'].default_value=.82
    rb.inputs['IOR'].default_value=1.408
    sweep('Bridge',data['bridge'],.69,.86,paint,count=18)
    for j in range(2):
        side=['.R','.L'][j]
        sign=j*2-1
        rim=data['rims'][j]
        # Smooth variation in rim gauge between brow bar and lower rim.
        width=(.397+.058*np.tanh((rim[:,1]-16)/9))*cfg['rim']
        if precision:
            width=data['radii'][j]*cfg['rim']
        sweep('Eyewire'+side,rim,width,.69,paint,True,20)
        lens('Lens'+side,data['shells'][j],optic)
        hinge=data['hinges'][j]
        sweep('Hinge'+side,hinge,1.34,1.45,paint,count=18)
        h=hinge[-3]
        sweep('Pivot pin'+side,np.array([h+[0,-1.43,0],h+[0,1.43,0]]),.72,.72,steel)
        arm=data['temples'][j]
        cut=86 if precision else 59
        sweep('Temple'+side,arm[:cut+4],.79,1.06,paint,axis=(0,1,0))
        t=np.linspace(0,1,len(arm)-cut)
        sweep('Earpiece'+side,arm[cut:],1.+.47*np.sin(t*np.pi),
              1.28+.74*np.sin(t*np.pi),rubber,axis=(0,1,0))
        stem=data['supports'][j]
        sweep('Pad arm'+side,stem,.35,.35,steel)
        anchor=stem[-1]
        pad_t=np.linspace(-1.,1.,20)
        mid=anchor+[-sign*.46,0.,-.47]
        path=mid+pad_t[:,None]*[sign*1.32,-4.1,-.72]
        taper=np.sqrt(np.maximum(1.-pad_t*pad_t,.0001))
        sweep('Nose rest'+side,path,taper*.81,taper*1.77,resin,count=20)
        pin=np.stack([anchor+[0,0,-.42],anchor+[0,0,.68]])
        sweep('Pad screw'+side,pin,.83,.83,steel,axis=(0,1,0))
        if precision:
            pin=anchor+np.array([[0.,-.24,-.8],[0.,-.24,.03]])
            sweep('Pad socket'+side,pin,1.18,1.34,paint,axis=(0,1,0))
    return col
