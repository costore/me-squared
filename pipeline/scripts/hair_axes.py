"""Balance each fibre's apparent width in the real camera with an inferred side taper."""
import numpy as np
from .common import ROOT,CP,digest,read,write
from . import falloff as f,temporal_transport as project

WORK=CP/'feedback'
OPT={**f.OPT,**read(ROOT/'configs/hair-axes.json')}


def plane(v,rays):
    return v-(v*rays).sum(1,keepdims=True)*rays


def projected(v,rays):
    return np.linalg.norm(plane(v,rays),axis=1)


def reconcile(v,rays,gains,direction,opt=OPT):
    """Solve for chord times diameter. Oriented area and chord scale are separated later."""
    if (v.ndim!=2 or v.shape[1]!=3 or gains.shape!=(len(v),2) or
        not np.isfinite(gains).all() or not np.isfinite(v).all() or
        not np.allclose(np.linalg.norm(rays,axis=1),1.,atol=.0005) or direction<0.):
        raise ValueError('Missing paired optical axes')
    v=v.astype('d')
    u=np.array([1.,0.,0.])
    initial=np.column_stack([projected(v,rays),np.linalg.norm(v[:,1:],axis=1)])
    goal=initial*np.exp(np.clip(gains,*opt['limit']))
    base=np.cross(rays,v)
    base/=np.maximum(.01,np.linalg.norm(base,axis=1,keepdims=True))
    ridge=opt['ridge']
    q=v.copy()
    for _ in range(5):
        vectors=np.stack([plane(q,rays),plane(q,u)],axis=1)
        dist=np.linalg.norm(vectors,axis=2)
        g=vectors/np.maximum(.015,dist[:,:,None])
        j=np.concatenate([g,base[:,None]*direction],axis=1)
        target=np.column_stack([goal-dist,-direction*np.sum(base*q,axis=1)])
        system=np.einsum('nki,nkj->nij',j,j)+ridge*np.eye(3)
        rhs=np.einsum('nki,nk->ni',j,target)-ridge*(q-v)
        delta=np.linalg.solve(system,rhs[:,:,None])[:,:,0]
        q+=delta
    return q


def shape(p,r,b,strength,log_width,opt=OPT):
    base=p[:,-1]-p[:,0]
    shift=base+(b-base)*strength[:,None]
    scale=np.exp(np.clip(log_width*strength,-.26,.28))
    ratio=np.clip(r[:,0]*scale,*opt['width_mm'])/r[:,0]
    ratio=np.where((abs(log_width)*strength)<1.e-10,1.,ratio)
    t=shift/ratio[:,None]-base
    t*=np.minimum(1.,opt['max_shift_mm']/np.maximum(1.e-6,np.linalg.norm(t,axis=1,keepdims=True)))
    q=p+t[:,None]*np.linspace(0.,1.,p.shape[1])[None,:,None]
    return q.astype(p.dtype),(r*ratio[:,None]).astype(r.dtype)


def nominate(scores,values,opt=OPT):
    return project.rank(scores,values,opt)


def geometry(src,view,opt=OPT):
    from .temple_light import registry
    from .camera import Camera
    area,p,r,total=registry(src,opt)
    origin=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0]).origin
    ray=origin-p[:,0]
    ray=ray/np.linalg.norm(ray,axis=1,keepdims=True)
    section=next(item for item in f.tc.targets(view) if item['sign']==area['sign'])
    visible=f.image_prior(src,view,section,p,opt)
    density=f.density(area,p,r,opt)
    if f.flare(density)<opt['guard']['minimum']:
        raise f.Weak('Temple variation already below measurement threshold')
    goal=f.decreasing(density)
    from .raster import sample
    correction=np.clip(np.log((goal+.0045)/(density+.0045)),*opt['log_gain'])
    trend=sample(correction.astype('f'),area['xy']-.5)
    offset=area['xy'][:,0]+opt['distance_mm'][0]
    height=np.exp(-.5*((p[:,0,1]-opt['height_centre'])/opt['height_sigma'])**2)
    rear=np.exp(-.5*((offset-opt['rear_peak_mm'])/opt['rear_width'])**2)*height
    tuft=np.exp(-.5*((offset+5.6)/8.1)**2)*height
    return dict(rays=ray,photo=np.clip(visible,-.23,.31),side=trend,rear=rear,
             tuft=tuft,p=p,r=r,total=total,area=area,height=height)


def variant(measured,mode,opt=OPT):
    from .regions import smooth
    front,side,behind,thickness,angle=mode
    p,r=measured['p'],measured['r']
    if not np.any(mode):
        return p.copy(),r.copy()
    large=smooth((r[:,0]-.024)/.021)
    rear=behind*measured['rear']
    direction=side*measured['side']*(.58+.42*measured['height'])+rear*opt['rear_fill']
    sensor=front*measured['photo']*opt['brightness']
    b=reconcile(p[:,-1]-p[:,0],measured['rays'],np.column_stack([sensor,direction]),angle,opt)
    # With both projections fixed, use the remaining degree of freedom to keep
    # the coarsest diameters from forming an isolated patch of black strokes.
    width=thickness*(.52*direction-.16*measured['tuft']*large+.15*rear)
    return shape(p,r,b,measured['area']['w'],width,opt)


def safeguard(scalp,measured,mode,opt=OPT):
    from .anchor import stats
    p,r=measured['p'],measured['r']
    q,t=variant(measured,mode,opt)
    contact=scalp.distance(q[:,[0,-1]])[0]
    old=p[:,-1]-p[:,0]
    new=q[:,-1]-q[:,0]
    length=np.linalg.norm(old,axis=1)
    revised=np.linalg.norm(new,axis=1)
    cosine=(new*old).sum(1)/np.maximum(revised*length,.0001)
    skip=(contact[:,1]<opt['tip_floor'])|(cosine<opt['cosine'])|(revised<.64*length)|(revised>1.52*length)
    q[skip]=p[skip]
    t[skip]=r[skip]
    shift=np.linalg.norm(q-p,axis=2)
    guard=stats(scalp.distance(q[:,[0,-1]])[0])
    if (guard['unattached'] or guard['submerged_tips'] or not np.array_equal(q[:,0],p[:,0]) or
         shift.max()>opt['max_shift_mm']+1.e-5):
        raise f.Weak('Hair lost contact with the scalp')
    score=f.flare(f.density(measured['area'],q,t,opt))
    return q,t,dict(reversal=score,contacts=guard,limits=int(skip.sum()),peak_mm=shift.max(),
        mean_mm=shift[:,-1].mean(),diameter_change=np.percentile(t[:,0]/r[:,0],[2,50,98]))


def create(src,lab,view,opt=OPT):
    from .anchor import Contact
    info=lab/'motion.json'
    path=lab/'motion.npz'
    sha=digest(src/'portrait.blend')
    if info.is_file():
        record=read(info)
        if (record['options']!=opt or record['input']!=sha or record['digest']!=digest(path)
                 or len(record['records'])!=len(opt['options'])):
            raise ValueError('Wrong optical coverage series')
        return record
    measured=geometry(src,view,opt)
    lab.mkdir(exist_ok=True,parents=True)
    scalp=Contact.surface(CP/read(src/'params.json')['material']['bake_dir'])
    steps=[safeguard(scalp,measured,k,opt) for k in opt['options']]
    pos,radius,data=zip(*steps)
    if not (np.array_equal(pos[0],measured['p']) and np.array_equal(radius[0],measured['r'])):
        raise ValueError('Missing unedited hair control')
    temp=path.with_suffix('.partial.npz')
    np.savez_compressed(temp,points=np.stack(pos),radii=np.stack(radius),ids=measured['area']['ids'],
        photo=measured['photo'],rear=measured['rear'],side=measured['side'],rays=measured['rays'])
    temp.replace(path)
    write(info,dict(input=sha,source=src.name,initial=measured['total'],sign=measured['area']['sign'],
         file=path.relative_to(CP).as_posix(),records=data,options=opt,digest=digest(path)))
    print('Dual exposure coverage',np.round([t['reversal'] for t in data],5),flush=True)
    return read(info)


def frontal(src,lab,view,opt=OPT):
    doc=create(src,lab,view,opt)
    return f.exposure(src,lab/'front',view,doc,list(range(len(doc['records']))),opt['samples'],opt['seed'])


def study(src,lab,view,opt=OPT):
    scores=frontal(src,lab,view,opt)
    info=read(lab/'motion.json')
    values=[t['reversal'] for t in info['records']]
    mode=nominate(scores,values,opt)
    record=dict(selected=mode,initial=scores,priors=values,verified=False,source=digest(lab/'motion.json'))
    print('Nominee',mode,flush=True)
    if mode:
        check=f.exposure(src,lab/'check',view,info,[0,mode],opt['confirm_samples'],opt['seed']+792)
        record.update(secondary=check,front_ok=f.preserved(scores[0],scores[mode],opt) and f.preserved(*check,opt))
        cams=[('right' if info['sign']<0 else 'left')+d for d in ('45','90')]
        angles=[project.angle(src,lab/k,info,k,mode,opt) for k in cams]
        record.update(cameras=cams,angular=angles,angular_ok=project.angular_pass(angles,opt))
        record.update(verified=bool(record['angular_ok'] and record['front_ok']))
    write(lab/'decision.json',record)
    return record


def proposal(parent,folder,cfg,view):
    """Reconcile projected shaft areas at each fixed follicle, distributing changes between strand angle, length and taper. Retain only edits with an independent frontal crop and relit side improvements."""
    from .coverage import read_hair
    from .lash_fit import revise
    from .shaft_flow import variant as apply
    src=WORK/read(WORK/'temple_light.json')['best']
    for file in ['albedo.png','delta.npy','bindings.npz']:
        if digest(src/file)!=digest(parent/file):
            src=parent
            break
    p0,r0=read_hair(src,'scalp')
    lab=folder/'shape'/src.name
    result=study(src,lab,view)
    if not result['verified']:
        raise f.Weak('Dual projection failed an independent coverage test')
    info=read(lab/'motion.json')
    mode=result['selected']
    def transform(key,p,r):
        if key!='scalp':
            return p,r,None
        if not np.array_equal(p,p0) or not np.array_equal(r,r0):
            raise f.Weak('Changed temple registration')
        with np.load(CP/info['file']) as series:
            q,t=apply(p,r,series,mode)
        if not np.array_equal(p[:,0],q[:,0]):
            raise ValueError('Changed follicle coordinates')
        return q,t,info['records'][mode]
    proof=revise(parent,folder,cfg,transform)
    cfg['native']=dict(shaft_flow=dict(source=info,mode=mode,expected=cfg['hair_variant']))
    return dict(diagnostics=proof['diagnostics'],source=src.name,options=info['options']['options'][mode],
        tests=result,evidence=digest(lab/'decision.json'),
        limitation='Hidden strand shape remains conditional on a haircut prior. Only the frontal crop has a photographic target.')


def main():
    from .revision import search
    return search('lateral_skin','hair_axes','p206_axes',proposal,project.criterion,
                 'front face right45 left45 right90 left90 back',errors=(f.Weak,f.tc.Weak))


if __name__=='__main__':
    main()
