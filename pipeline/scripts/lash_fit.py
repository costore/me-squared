"""Root and curve palpebral lashes on the anterior surface of the displaced eyelid."""
import numpy as np
from .common import CP,ROOT,CONFIG,read,write


def support(high,scale):
    from .face_model import triangulate
    from .raster import rasterize,sample
    v=np.load(high/'portrait_sculpt.npy')
    q=np.load(high/'registered.npz')['q']
    near=(v[:,2]>58.)&(v[:,1]>7)&(v[:,1]<59)&(abs(v[:,0])<61.)
    tri=triangulate(q[near[q[:,0]]])
    def xy(p):
        return (p[...,:2]+[59.,-10.])*scale-.5
    z=165.-rasterize(xy(v),tri,165.-v[:,2],round(118*scale),round(46*scale))[0]
    def fetch(p):
        return sample(z,xy(p))
    return fetch


def check(p,depth):
    v=depth(p)
    clearance=p[:,:,2]-v
    ok=clearance>.02
    chord=np.linalg.norm(np.diff(p,axis=1),axis=2)
    visible=(chord*ok[:,1:]).sum(1)
    root=clearance[:,0]
    return dict(buried_roots=float(np.mean(root<0.)),exposed_tips=float(np.mean(ok[:,-1])),
         visible_mm_p10_median_p90=np.percentile(visible,[10,50,90]),
         exposed_midpoint=float(np.mean(ok[:,p.shape[1]//2])),
         root_depth_mm=np.percentile(-root,[1,50,99]),max_segment=float(np.max(chord)))


def shape(p,r,upper,depth,rng,scale):
    """Follow the anterior lid near the root. A smooth arc leaves the skin and turns at the tip."""
    n=len(p)
    s=np.linspace(0.,1.,n)
    side=np.sign(np.median(p[:,0,0]))
    side=side if side else 1.
    t=np.linspace(0.,1.,13)[None]
    # Keep relative spacing of measured lid sites. Re-seat them just within the
    # convex rolled margin, away from the tear film and the posterior wall.
    roots=p[:,0].astype('d').copy()
    move=(.12 if upper else -.32)+rng.normal(0.,.065,n)
    roots[:,1]+=move
    z=depth(roots)
    for _ in range(6):
        bad=(z<roots[:,2]-1.4)|(z>roots[:,2]+4.4)
        if not bad.any():
            break
        roots[bad,1]+=.12 if upper else -.12
        z=depth(roots)
    if np.any((z<roots[:,2]-2.15)|(z>roots[:,2]+5.)):
        raise ValueError('Lash line is outside the reconstructed eyelid')
    roots[:,2]=z-rng.uniform(.092,.157,n)
    length_profile=np.sin(np.pi*s**1.26)**.8
    base=(2.31+2.56*length_profile if upper else 1.12+1.69*length_profile)
    length=scale*rng.uniform(.79,1.22,n)*base
    # Adjacent lashes share an average exit direction in small, irregular fans.
    fan=(rng.normal(0.,.105,n)+np.interp(s,np.linspace(0.,1.,23),rng.normal(.0,.093,23)))
    x=side*(s*.62-.123+fan)
    if upper:
        angle=rng.normal(-.48,.117,n)
        curve=np.clip(rng.normal(.397,.14,n),.21,.64)
        width=np.clip(r[:,0]*rng.uniform(.76,1.06,n),.016,.037)
    else:
        angle=rng.normal(-.65,.108,n)
        curve=np.clip(rng.normal(.239,.084,n),.07,.39)
        width=np.clip(r[:,0]*rng.uniform(.58,.95,n),.011,.023)
    norm=length/np.sqrt(1.+x*x+(angle+curve)**2)
    out=np.broadcast_to(roots[:,None],(n,t.size,3)).copy()
    out[:,:,0]+=norm[:,None]*(x[:,None]*t+rng.normal(0.,.21,n)[:,None]*(t*t-t))
    out[:,:,1]+=norm[:,None]*(angle[:,None]*t+curve[:,None]*t*t)
    out[:,:,2]+=norm[:,None]*(t+.108*t*(1.-t))
    # Add the minimum forward bend required to clear the anterior surface.
    z=depth(out)
    floor=z+(.19*t+.043)
    residual=np.maximum(0.,floor-out[:,:,2])
    # A soft maximum over a strand prevents kinks from individual displaced pores.
    envelope=1.-(1.-t)**3
    boost=np.max(residual[:,1:]/envelope[:,1:],axis=1)
    out[:,:,2]+=envelope*boost[:,None]
    rad=width[:,None]*(.035+.965*(1.-t**1.93)**1.14)
    return out.astype('f'),rad.astype('f')


def revise(parent,folder,cfg,transform):
    from .coverage import read_hair
    source=CP/cfg.get('hair_variant','07_groom')
    out=folder/'strands'
    out.mkdir(exist_ok=True)
    keys=read(source/'groom.json')
    bind=dict(np.load(folder/'bindings.npz'))
    summary={}
    records={}
    for key in keys:
        p,r=read_hair(parent,key)
        p,r,rec=transform(key,p,r)
        if not (np.isfinite(p).all() and np.isfinite(r).all() and np.min(r)>0 and r.shape==p.shape[:2]):
            raise ValueError('Invalid fibre geometry at '+key)
        cfg['groom'][key+'_radius']=cfg['groom'][key+'_length']=1.
        if rec:
            records[key]=rec
        summary[key]=dict(count=len(p),mean_radius_mm=r[:,0].mean(),
              length_mm=np.mean(np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)))
        np.savez(out/(key+'.npz'),positions=p.astype('f'),radii=r.astype('f'))
        bind[key]=np.zeros_like(p[:,0],dtype='f')
    np.savez(folder/'bindings.npz',**bind)
    write(out/'groom.json',summary)
    cfg['hair_variant']=out.relative_to(CP).as_posix()
    return dict(diagnostics=records,manifest=summary)


def proposal(parent,folder,cfg,view):
    """Re-seat lower lashes on the anterior lid, replacing subdermal segments with finer tapered fans."""
    settings=read(ROOT/'configs/fibre.json')['lid']
    depth=support(CP/cfg['material'].get('bake_dir','09_sculpt'),settings['grid_per_mm'])
    rng=np.random.default_rng(settings['seed'])
    def change(key,p,r):
        if key!='lashes':
            return p,r,None
        start=0
        groups=[]
        stats={}
        for side in ('R','L'):
            for row in ('upper','lower'):
                count=CONFIG['groom']['lash_'+row]
                v,w=p[start:start+count],r[start:start+count]
                if len(v)!=count:
                    raise ValueError('Lash count does not match the retained root groups')
                next_v,next_w=shape(v,w,row=='upper',depth,rng,settings[row+'_length'])
                groups.append((next_v,next_w))
                stats[row+'.'+side]=dict(before=check(v,depth),after=check(next_v,depth))
                start+=count
        if start!=len(p):
            raise ValueError('Unknown lash grouping')
        return np.vstack([x[0] for x in groups]),np.vstack([x[1] for x in groups]),stats
    result=revise(parent,folder,cfg,change)
    cfg['quality']=settings['samples']
    result.update(settings=settings)
    return result


def criterion(parent,folder,before,after):
    data=read(folder/'changes.json')['updates']
    checks=data['diagnostics']['lashes']
    root_ok=all(v['after']['buried_roots']>.99 and v['after']['exposed_tips']>.99 and
          v['after']['exposed_midpoint']>.99 and v['after']['max_segment']<1.4 for v in checks.values())
    err=after['regions']['eyes']['delta_e76']-before['regions']['eyes']['delta_e76']
    return root_ok and err<=data['settings']['max_eye_delta'],dict(eye_delta_e_change=err,lash_geometry_ok=root_ok)
