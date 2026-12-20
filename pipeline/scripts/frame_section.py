"""Small physical adjustments to the metal stock at each radial sample, in mm."""
import numpy as np


def unit(x):
    d=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.min(d)<1.e-9 or not np.isfinite(d).all():
        raise ValueError('Undefined wire axis')
    return x/d


def axis(p):
    return unit(np.roll(p,-1,axis=0)-np.roll(p,1,axis=0))


def inside(p):
    n=axis(p)[:,[1,0,2]]*[1.,-1.,0.]
    return unit(n*np.sign(np.sum((p.mean(0)-p)*n,axis=-1,keepdims=True)))


def roll(p,r,w,l,params):
    """Change centre, section thickness, projected insert width and seat angle.

    Centre and thickness move the attached inlay. Its pivot is on the
    internal fillet so that specular shape is fitted in 3D, without a decal.
    """
    v=np.asarray(params,float)
    if (v.shape!=(len(p),4) or not np.isfinite(v).all() or
            (abs(v)>[.22,.34,.55,.38]).any() or np.min(r)<.13 or
            not np.isfinite(p).all() or not np.isfinite(r).all()):
        raise ValueError('Invalid calibrated section')
    inward=inside(p)[:,None]
    n=inward[:,:,:2]
    def lateral(q):
        return np.sum((q[:,:,:2]-p[:,None,:2])*n,axis=-1)
    delta,gauge,lip,tilt=v.T[:,:,None]
    a=w+inward*(delta+np.expm1(gauge)*lateral(w))[:,:,None]
    # Rotate around sample 3, the start of the visible bevel. Do not try
    # to derive its depth from a constant across differently sized rims.
    u=(lateral(l)-r[:,None])*np.exp(lip)
    rise=l[:,:,2]-l[:,3:4,2]
    u1=u*np.cos(tilt)+rise*np.sin(tilt)
    z1=rise*np.cos(tilt)-u*np.sin(tilt)
    b=l+inward*(delta+r[:,None]*np.exp(gauge)+u1-lateral(l))[:,:,None]
    b[:,:,2]+=z1-rise
    return a,b


def panels(v):
    along=np.roll(v,-1,0)-v
    around=np.roll(v,-1,1)-v
    return np.stack([np.cross(along,around),np.cross(np.roll(along,-1,1),np.roll(around,-1,0))])


def measure(w,l,a,b):
    """Protect both triangles of every swept quad and the finite seat."""
    info=[]
    for start,end in ((w,a),(l,b)):
        s,t=panels(start),panels(end)
        area=np.linalg.norm(s,axis=-1)
        area_after=np.linalg.norm(t,axis=-1)
        cos=np.sum(t*s,axis=-1)/np.maximum(1.e-12,area*area_after)
        ratio=area_after/np.maximum(area,1.e-12)
        delta=np.linalg.norm(end-start,axis=-1)
        safe=(cos.min()>.61 and ratio.min()>.38 and ratio.max()<2.1 and delta.max()<.68)
        info.append(dict(min_cos=cos.min(),area_interval=[ratio.min(),ratio.max()],peak_mm=delta.max(),safe=bool(safe)))
    return dict(wire=info[0],lip=info[1],safe=all(x['safe'] for x in info))


def read_state(folder):
    import bpy
    from . import scene
    from .common import read
    cfg=read(folder/'params.json')
    def raw(name,count):
        obj=bpy.data.objects[name]
        if not np.allclose(obj.matrix_local,np.eye(4),atol=1.e-6):
            raise ValueError('Unregistered optical transform')
        v=np.empty(len(obj.data.vertices)*3,'f')
        obj.data.vertices.foreach_get('co',v)
        return v.reshape(-1,count,3)@scene.BASIS*1000.
    with np.load(folder/'optics.npz') as data:
        return [(p,r*cfg['glasses']['rim'],raw('Eyewire.'+s,20),raw('Inner bevel.'+s,13))
                for s,p,r in zip('RL',data['rims'],data['radii'])]


def finish(spec):
    import bpy
    for material,name,rough,paint in [
           ('Black plum lacquer','stock','roughness','paint'),
           ('Inner bevel • brushed alloy','insert','polish','alloy')]:
        surface=bpy.data.materials[material].node_tree.nodes['Principled BSDF']
        if not .035<=spec[rough]<=.62 or any(not 0.<x<.89 for x in spec[paint]):
            raise ValueError('Uncalibrated wire finish')
        surface.inputs['Roughness'].default_value=spec[rough]
        surface.inputs['Base Color'].default_value=(*spec[paint],1.)
        if name=='stock':
            if not .02<=spec['clear']<=.42 or not .1<=spec['coat']<=.75:
                raise ValueError('Uncalibrated top layer')
            surface.inputs['Coat Roughness'].default_value=spec['clear']
            surface.inputs['Coat Weight'].default_value=spec['coat']


def apply(base,config):
    import bpy
    from . import scene
    if len(config['shapes'])!=2:
        raise ValueError('Expected two registered wires')
    stats=[]
    for s,initial,theta in zip('RL',base,config['shapes']):
        a,b=roll(*initial,theta)
        check=measure(*initial[2:],a,b)
        if not check['safe']:
            raise ValueError('Folded section '+s+' '+str(check))
        for name,v in [('Eyewire.',a),('Inner bevel.',b)]:
            obj=bpy.data.objects[name+s]
            obj.data.vertices.foreach_set('co',np.ascontiguousarray(scene.world(v),'f').ravel())
            obj.data.update()
            obj['fit_max_mm']=float(check['wire' if name=='Eyewire.' else 'lip']['peak_mm'])
        stats.append(check)
    finish(config['finish'])
    bpy.context.view_layer.update()
    return stats


def install(config,folder):
    return apply(read_state(folder),config)
