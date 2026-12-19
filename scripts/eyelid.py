"""Tapered fluid meniscus over the lower lid margin and individual lash profiles."""
import numpy as np


def interpolate(points,n):
    """Densify the measured eyelid arc with endpoint-clamped cubic interpolation."""
    array=np.vstack([points[0],points,points[-1]])
    t=np.linspace(.51,len(points)-1.49,n)
    i=t.astype(int)
    r=(t-i)[:,None]
    a,b,c,d=[array[i+j] for j in range(4)]
    return b+.5*r*((c-a)+r*((2*a-5*b+4*c-d)+r*(3*(b-c)+d-a)))


def meniscus(vertices,side,height,n=146):
    base=1507 if side=='R' else 3721
    center=interpolate(vertices[base:base+17],n)
    x=np.linspace(.0,1.,n)
    taper=.143+.87*np.sin(np.pi*x)**.52
    taper*=height*(1.+.104*np.sin(21.*x)+.071*np.cos(34.*x+.46))
    # Concave section, along the true shifted lower lid, recessed on the
    # scleral side. The wall lies inside the anterior eyelid at the base.
    border=np.array([[-.82,-.16],[-.38,.41],[.05,.63],[.23,.42],[.31,-.12],[.42,-.95],
            [.59,-1.81],[.89,-2.67],[1.22,-3.23],[1.31,-3.64],[.18,-3.61],[-.58,-1.07]])
    values=center[:,None,:]+np.zeros((1,len(border),3))
    values[:,:,1:]+=taper[:,None,None]*border[None,:,:]
    k=values.shape[1]
    ids=np.arange(n*k).reshape(n,k)
    f=np.stack([ids[:-1],np.roll(ids[:-1],-1,axis=1),
                np.roll(ids[1:],-1,axis=1),ids[1:]],axis=-1)
    if side=='R':
        f=f[:,:,::-1]
    return values.reshape(-1,3),f.reshape(-1,4)


def install(folder,settings):
    import bpy
    from .build_eyes import glass
    from .common import CP
    from . import scene
    with np.load(CP/'04_surface/view0_level1.npz') as geom:
        pose=geom['v']+np.load(folder/'delta.npy')
    tear=glass('Tear film • lid margin',1.336,settings['roughness'],settings['pass_through'],(.998,.994,.988))
    for side in ['R','L']:
        v,q=meniscus(pose,side,settings['height_mm'])
        edge=scene.mesh('Tear line.film.'+side,scene.world(v),q,'02 • Eyes',material=tear)
        edge['description']='Inferred fluid along the measured lower lid rim'
        edge.visible_shadow=False
        scene.subd(edge,1,2)
    bpy.context.scene.cycles.max_bounces=11
    bpy.context.scene.cycles.transmission_bounces=10


def sweep(points,radii,rng,opt):
    """Small variations in length, root exit direction and flex, anchored at each follicle."""
    vector=points-points[:,:1]
    count=len(points)
    t=np.linspace(0.,1.,points.shape[1])
    length=np.linalg.norm(vector[:,-1,:],axis=1)
    upper=vector[:,-1,1]>-.46*length
    gain=np.where(upper,rng.uniform(.86,1.29,count),rng.uniform(.75,1.38,count))
    out=vector*gain[:,None,None]
    angle=rng.uniform(-.14,.16,count)
    out[:,:,0]+=length[:,None]*angle[:,None]*t
    offset=np.where(upper,rng.normal(.066,.117,count),rng.normal(-.024,.12,count))
    arch=np.where(upper,rng.normal(.156,.084,count),rng.normal(-.061,.076,count))
    out[:,:,1]+=length[:,None]*(offset[:,None]*t+arch[:,None]*t*(1-t))
    total=np.linalg.norm(out[:,-1,:],axis=1)
    ratio=np.minimum(1.,opt['max_strand_mm']/np.maximum(.001,total))
    updated=points[:,:1]+out*ratio[:,None,None]
    gauge=np.where(upper,rng.uniform(.69,1.08,count),rng.uniform(.84,1.23,count))
    return updated.astype('f'),(radii*gauge[:,None]).astype('f')


def proposal(parent,folder,cfg,view):
    """Fit a wet meniscus on the lower eyelid arcs and vary lash tip angles while preserving the original follicle coordinates."""
    from .common import ROOT,CP,read,write
    from .coverage import read_hair
    from .glints import patches,summary
    from .feedback import load_rgb
    settings=read(ROOT/'configs/optical.json')['film']
    current=summary(load_rgb(parent/'matched.png',view['rgb'].shape[1::-1]),patches(view))
    target=summary(view['rgb'].astype('f')/255.,patches(view))
    spec=cfg['optical_scene']
    spec['meniscus']=settings['meniscus']
    for side in current:
        if 'iris' not in current[side]:
            continue
        factor=target[side]['iris']['y']/max(1.,current[side]['iris']['y'])
        spec['iris_gain'][side]*=np.clip(factor**.61,.77,1.31)
    source=CP/cfg.get('hair_variant','07_groom')
    destination=folder/'strands'
    destination.mkdir(exist_ok=True)
    bind=dict(np.load(folder/'bindings.npz'))
    table=read(source/'groom.json')
    frames={}
    for key,row in table.items():
        p,r=read_hair(parent,key)
        if key=='lashes':
            original=p.copy()
            p,r=sweep(p,r,np.random.default_rng(341),settings)
            change=abs(original[:,0]-p[:,0]).max()
            if change>1.e-5:
                raise ValueError('Displaced eyelash follicles')
            frames=dict(root_drift_mm=change,tip_change_mm=np.mean(np.linalg.norm(original[:,-1]-p[:,-1],axis=1)))
            row.update(mean_radius_mm=np.mean(r[:,0]),length_mm=np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1).mean())
        np.savez(destination/(key+'.npz'),positions=p,radii=r)
        cfg['groom'][key+'_radius']=cfg['groom'][key+'_length']=1.
        bind[key]=np.zeros_like(p[:,0])
    cfg['groom']['specular']['lashes']=settings['reflectance']
    write(destination/'groom.json',table)
    np.savez(folder/'bindings.npz',**bind)
    cfg.update(hair_variant=destination.relative_to(CP).as_posix(),quality=settings['samples'])
    return dict(variation=frames,settings=settings,iris=spec['iris_gain'],target=target,prior=current)


def criterion(parent,folder,before,after):
    from .common import read
    row=read(folder/'changes.json')['updates']['variation']
    first,second=before['regions']['eyes'],after['regions']['eyes']
    return row['root_drift_mm']<.0005 and second['delta_e76']<=first['delta_e76']+.38,dict(
          eyelash_change_mm=row['tip_change_mm'],eye_color=[first['delta_e76'],second['delta_e76']])
