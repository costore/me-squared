"""Fit the visible envelope of a very short haircut, including grazing-angle fibres."""
import numpy as np
import cv2 as cv
from .common import CP,ROOT,read,write,digest
from .feedback import WORK,load_rgb
from .transport import LUMA
from .regions import smooth,blur,inflate
from .finesse import GuideFailure

OPT=read(ROOT/'configs/crown-fit.json')


def exposure(normal,view,coverage):
    cosine=(normal*view).sum(1)/np.maximum(1.e-9,np.linalg.norm(view,axis=1))
    return smooth((cosine+.28)/.32)*coverage


def reform(p,r,c,view,active,edge,settings,seed):
    """Bound physical trim, orientation, calibre and a spatially varying pale fraction."""
    rng=np.random.default_rng(seed)
    mask=active*edge if settings.get('outer') else active
    unit=view/np.maximum(1.e-9,np.linalg.norm(view,axis=1)[:,None])
    noise=rng.normal(size=(len(p),4)).clip(-1.98,1.98)
    tilt=mask*(settings.get('tilt',0.)+.72*settings.get('jitter',0.)*noise[:,1])
    curve=p-p[:,:1]
    a=np.cos(tilt)[:,None,None]
    b=np.sin(tilt)[:,None,None]
    axis=unit[:,None]
    glide=curve*a+np.cross(axis,curve)*b+(1.-a)*axis*np.sum(curve*axis,axis=2,keepdims=True)
    growth=1.+mask*(-settings.get('trim',0.)+settings.get('jitter',0.)*.64*noise[:,0])
    q=p[:,:1]+glide*np.clip(growth,.42,1.36)[:,None,None]
    t=np.linspace(0.,1.,p.shape[1],dtype='f')
    width=1.+mask*(settings.get('scale',0.)+settings.get('spread',0.)*noise[:,2])
    taper=1.-mask[:,None]*settings.get('taper',0.)*t**1.6
    radius=np.clip(r*width.clip(.29,1.55)[:,None]*taper,.00011,OPT['cut_mm'])
    pearl=mask*settings.get('pearl',0.)*(.98+.29*noise[:,3])
    color=c+(1.-c)*pearl.clip(0.,.3)
    return tuple(np.where((mask>0.).reshape((-1,)+(1,)*(v.ndim-1)),v,base).astype(base.dtype)
                  for v,base in [(q,p),(radius,r),(color,c)])


def attachment(p,q,details):
    info=details['after']
    return (info['unattached']==0 and info['submerged_tips']==0 and
            np.linalg.norm(q[:,0]-p[:,0],axis=1).max()<OPT['tolerance_mm'] and np.isfinite(q).all())


def mask_reserve(shape,scale,size):
    block=max(3,round(size*scale))
    y,x=np.ogrid[:shape[0],:shape[1]]
    return ((x//block+3*(y//block))%5==2)


def feature(image,ok,scale):
    """Prevent withheld edge or silhouette colour from entering a training convolution."""
    valid=ok.astype('f')
    rgb=image.astype('f')*valid[...,None]
    lum=rgb@LUMA
    def reduce(x,s):
        norm=blur(valid,scale*s)
        den=np.maximum(.0001,norm)
        return blur(x,scale*s)/(den if x.ndim==2 else den[:,:,None])
    bank=[.69*rgb,.87*reduce(rgb,3.58)]
    for radius in (.79,1.81,4.63):
        detail=(lum-reduce(lum,radius))*valid
        strength=np.sqrt(.000021+reduce(detail**2,3.4+radius))
        bank.extend([.43*detail,1.68*strength])
    base=reduce(lum,.71)
    u,v=(cv.Sobel(base,cv.CV_32F,i,1-i,ksize=3,scale=.125) for i in (1,0))
    for v in (u,v,.7071*(u+v),.7071*(u-v)):
        bank.append(.88*np.sqrt(.000026+reduce(v**2*valid,3.47)))
    return np.dstack(bank).astype('f')*valid[...,None]


def winner(before,after):
    for part in ['fit','held']:
        a,b=before[part],after[part]
        if (b['score']>=a['score']*.995 or b['profile']>a['profile']*1.017 or
               b['edge']>a['edge']*1.008 or b['shift']>a['shift']*1.073 or
               b['orientation']>a['orientation']*1.051):
            return False
    return True


def outline(visible,region,px):
    def distance(a):
        return cv.distanceTransform(a.astype('u1'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
    d=(distance(visible)-distance(~visible))/px
    halo=blur(inflate(region,18.*px),2.43*px)
    edge=1.-smooth((np.abs(d)-4.)/22.)
    keep=halo*smooth((d+20.)/6.)
    return keep,edge*keep


def support(parent,folder,view,opt):
    from .coverage import read_hair
    from .surface_contact import Surface
    from .regions import masks
    from .hair_density import geometry
    from .raster import sample
    from .centered_guides import record,observe
    isolation=folder/'isolation'
    isolation.mkdir(exist_ok=True,parents=True)
    key='scalp'
    bare=record(parent,isolation,key,view,opt)
    shift,registration=observe(parent,view,key,bare,isolation/'trace.png')
    write(folder/'alignment.json',registration)
    cfg=read(parent/'params.json')
    p,r=read_hair(parent,key)
    pigment=cfg['optical_scene']['filament'][key]
    if digest(CP/pigment['file'])!=pigment['sha']:
        raise ValueError('Changed shaft reflectance')
    c=np.load(CP/pigment['file'])
    if len(c)!=len(p):
        raise ValueError('Inconsistent scalp topology')
    px=view['row']['face_width_px']/710.
    w,h=view['rgb'].shape[1::-1]
    x,y,s,t=read(isolation/'isolation.json')['box']
    x,y,s,t=max(x+13,1),max(y+13,1),min(s-13,w-1),min(t-13,h-1)
    box=np.s_[y:t,x:s]
    cam,depth,_=geometry(parent)
    keep,edge=outline(depth<6000.,masks(view)['scalp'],px)
    base=Surface.surface(CP/cfg['material']['bake_dir'])
    normals=base.distance(p[:,0],k=3)[1]
    ray=cam.origin-p[:,0]
    uv=cam.project(p)+shift
    active=exposure(normals,ray,sample(keep,uv).max(1))
    grazing=sample(edge,uv).max(1)
    # Grazing rays may first reach a tip on the far side of the silhouette.
    # Include such roots and fade to zero before reaching the occiput.
    if int((active>.3).sum())<opt['minimum']:
        raise GuideFailure('No measurable scalp outline')
    center=((uv[:,1:]+uv[:,:-1])*.5).mean(1)-[x,y]
    size=(s-x,t-y)
    mask=keep[box]
    outline_mask=edge[box]
    hold=mask_reserve(mask.shape,px,opt['tile'])
    hidden=load_rgb(bare,(w,h))[box]
    visible=load_rgb(isolation/'trace.png',(w,h))[box]
    opacity=np.clip(np.log((hidden@LUMA+.04)/(visible@LUMA+.04)),0.,1.2)
    bound=(.34+.75*smooth(blur(opacity,4.*px)/.21)+.72*outline_mask)*mask
    np.savez_compressed(folder/'visible.npz',active=active.astype('f'),weight=bound,held=hold,edge=outline_mask,
        position=np.clip(center,[0.,0.],np.asarray(size)-1.).astype('f'),grazing=grazing)
    return [x,y,s,t],(p,r,c),ray,active,grazing


def archive(folder,i,values):
    p,r,c=values
    if (not all(np.isfinite(v).all() for v in values) or r.min()<=.0 or np.max(c)>1. or c.min()<0.
       or p.shape[:2]!=r.shape or c.shape!=(len(p),)):
        raise ValueError('Invalid scalp dose')
    out=folder/('%02d.npz'%i)
    np.savez(out,p=p.astype('f'),r=r.astype('f'),c=c.astype('f'))
    return dict(index=i,sha=digest(out))


def capture(parent,folder,view,opt=OPT):
    from .runtime import blender
    folder.mkdir(exist_ok=True,parents=True)
    task=folder/'survey.json'
    if not task.exists():
        box,base,ray,active,grazing=support(parent,folder,view,opt)
        entries=[archive(folder,0,base)]
        for i,setting in enumerate(opt['controls'],1):
            v=reform(*base,ray,active,grazing,setting,opt['seed'])
            entries.append(archive(folder,i,v))
        write(task,dict(steps=entries,scene=digest(parent/'portrait.blend'),settings=opt,
            samples=opt['probe_samples'],seed=opt['seed'],box=box,wh=view['rgb'].shape[1::-1],
            count=len(base[0]),observable=int((active>.3).sum()),support=digest(folder/'visible.npz')))
    job=read(task)
    if (job['scene']!=digest(parent/'portrait.blend') or job['settings']!=opt or
            digest(folder/'visible.npz')!=job['support']):
        raise ValueError('Changed scalp experiment')
    path=folder/'observed.json'
    if not path.exists():
        blender('Hairline sweep','probe_crown',folder,file=parent/'portrait.blend',log=folder/'transport.log')
    scans=read(path)
    if scans['plan']!=digest(task) or scans['sha']!=[digest(folder/('%02d.png'%q['index'])) for q in job['steps']]:
        raise ValueError('Incorrect cut responses')
    return job


def evaluate(goal,actual,weight,edge,held,px):
    def part(use):
        w=weight*use
        z=w*edge
        if min(w.sum(),z.sum())<40.:
            raise GuideFailure('No reliable envelope of the haircut')
        delta=(actual-goal)@LUMA
        diff=abs(feature(actual,use,px)-feature(goal,use,px))
        def avg(values):
            return float(np.average(values,weights=w))
        edge_error=np.average(abs(delta),weights=z)
        appearance=avg(diff[:,:,:3].mean(2))
        broad=avg(diff[:,:,3:6].mean(2))
        power=avg(diff[:,:,7:12:2].mean(2))
        orientation=avg(diff[:,:,12:].mean(2))
        bias=np.average(actual-goal,axis=(0,1),weights=np.broadcast_to(w[:,:,None],actual.shape))
        shift=abs(bias).mean()
        score=appearance+1.13*broad+.59*edge_error+1.27*power+.93*orientation+.38*shift
        return dict(score=score,edge=edge_error,profile=broad,shift=shift,orientation=orientation,
                    structure=power,rgb=bias,appearance=appearance,sites=int((w>.1).sum()))
    return dict(fit=part(~held),held=part(held))


def extrapolate(base,adjusted,amount,taper,opt=OPT):
    p,r,c=base
    q,w,d=adjusted
    v=p+np.clip(amount,0.,1.48)*(q-p)
    width=r+amount*(w-r)
    width=np.clip(width,.29*r,np.maximum(r,opt['cut_mm']))
    pigment=np.clip(c+min(1.48,taper)*(d-c),0.,1.)
    return v,width,pigment


def reader(folder,view):
    spec=read(folder/'survey.json')
    x,y,a,b=spec['box']
    crop=np.s_[y:b,x:a]
    scale=view['row']['face_width_px']/710.
    with np.load(folder/'visible.npz') as data:
        wt,edge,held=[data[k] for k in ('weight','edge','held')]
    goal=view['rgb'][crop].astype('f')/255.
    def inspect(path):
        image=load_rgb(path,spec['wh'])[crop]
        return evaluate(goal,image,wt,edge,held,scale)
    return inspect


def solve(parent,folder,view,opt=OPT):
    from .cuticle import coefficients,weights,combine
    cv.setNumThreads(4)
    job=capture(parent,folder,view,opt)
    px=view['row']['face_width_px']/710.
    active=folder/'regional.npz'
    summary=folder/'solver.json'
    if summary.is_file() and active.is_file() and read(summary)['solution']==digest(active):
        return read(summary)
    a,b,c,d=job['box']
    shape=c-a,d-b
    scale=px*opt['spacing']
    with np.load(folder/'visible.npz') as z:
        importance=z['weight']
        reserved=z['held']
        pos=z['position']
        visible=z['active']
    train=~reserved
    y,x=np.where((importance>.046)&train)
    if len(x)>opt['capacity']:
        subset=np.random.default_rng(opt['seed']).choice(len(x),opt['capacity'],replace=False)
        y,x=y[subset],x[subset]
    points=np.column_stack((x,y))
    confidence=importance[y,x]
    get=lambda x0:feature(x0,train,px)[y,x]
    goal=get(view['rgb'][b:d,a:c].astype('f')/255.)
    def extract(i):
        image=load_rgb(folder/('%02d.png'%i),job['wh'])[b:d,a:c]
        return get(image)
    baseline=extract(0)
    J=np.stack([extract(q['index'])-baseline for q in job['steps'][1:]],axis=2)
    coeff,log=coefficients(shape,points,J,goal-baseline,confidence,scale,opt)
    blend=weights(pos,shape,scale,coeff)
    blend[visible<1.e-4]=0.
    def load(entry):
        path=folder/('%02d.npz'%entry['index'])
        if digest(path)!=entry['sha']:
            raise ValueError('Changed cut')
        with np.load(path) as raw:
            return tuple(raw[k] for k in ('p','r','c'))
    base=load(job['steps'][0])
    trials=[load(i) for i in job['steps'][1:]]
    p,r,c=combine(base,trials,blend)
    np.savez_compressed(active,p=p,r=r,c=c,controls=coeff,weight=blend.astype('f'))
    result=dict(solver=log,solution=digest(active),step_mass=blend.sum(0),
        controls=len(job['steps'])-1,active=int((blend.sum(1)>.07).sum()),
        displacement_mm=np.percentile(np.linalg.norm(p[:,-1]-base[0][:,-1],axis=1)[visible>.11],[1,10,50,90,99,100]))
    write(summary,result)
    return result


def check(parent,folder,view,opt=OPT):
    from .surface_contact import Surface
    from .runtime import blender
    from .anchor import seat
    result=solve(parent,folder,view,opt)
    job=read(folder/'survey.json')
    output=folder/'validation'
    output.mkdir(exist_ok=True)
    plan=output/'survey.json'
    if not plan.exists():
        skin=Surface.surface(CP/read(parent/'params.json')['material']['bake_dir'])
        args=read(ROOT/'configs/anchor.json')['scalp']
        with np.load(folder/'00.npz') as f,np.load(folder/'regional.npz') as g:
            base=[f[k] for k in ('p','r','c')]
            proposed=[g[k] for k in ('p','r','c')]
        entries=[archive(output,0,base)]
        for i,factor in enumerate(opt['blends'],1):
            p,r,c=extrapolate(base,proposed,factor,factor)
            p,contact=seat(p,skin,*args,5)
            info=archive(output,i,[p,r,c])
            info.update(contact=contact,blend=factor,safe=bool(attachment(base[0],p,contact)))
            print('Check',factor,info['safe'],contact['after']['unattached'],contact['after']['submerged_tips'],flush=True)
            entries.append(info)
        write(plan,dict(job,steps=entries,seed=opt['seed']+433,samples=opt['validation_samples'],fit=result['solution']))
    meta=read(plan)
    path=output/'observed.json'
    if not path.exists():
        blender('Grazing hairline','probe_crown',output,file=parent/'portrait.blend',log=output/'test.log')
    proof=read(path)
    if proof['plan']!=digest(plan) or meta['fit']!=result['solution']:
        raise ValueError('Scalp validation changed')
    inspect=reader(folder,view)
    summary=[]
    for q in meta['steps']:
        j=q['index']
        image=output/('%02d.png'%j)
        if digest(image)!=proof['sha'][j]:
            raise ValueError('Stale scalp reference')
        values=inspect(image)
        summary.append(values)
        print('Envelope',j,*(round(values[k][x],5) for k in ('fit','held') for x in ['score','edge','profile','shift','orientation']),flush=True)
    ids=[i for i,v in enumerate(meta['steps']) if i and v['safe']]
    if not ids:
        raise GuideFailure('Unreliable taper')
    k=min(ids,key=lambda i:summary[i]['fit']['score'])
    record=dict(choice=k,results=summary,selected=meta['steps'][k],pass_held=winner(summary[0],summary[k]))
    write(folder/'selection.json',record)
    return record


def reliable(start,end,trial,comparison,opt=OPT):
    limits=opt['safety']
    return bool(trial['selected']['safe'] and trial['pass_held'] and winner(start,end) and
             comparison['dino'][1]<comparison['dino'][0]*limits['dino'] and
             comparison['aligned'][1]>=comparison['aligned'][0]-limits['detector'] and
             comparison['regional'][1,0]<comparison['regional'][0,0]*limits['hair'] and
             comparison['delta_e'][1,0]<comparison['delta_e'][0,0]+limits['delta_e'])


def proposal(parent,folder,cfg,view):
    """Measure a two-sided hairline against a paired bare scalp. Fit regional trim, calibre, curl and pigmentation, including backlit tips at grazing incidence. Verify coverage on new Cycles samples."""
    from .lash_fit import revise
    output=folder/'outline'
    result=check(parent,output,view)
    item=result['selected']
    if not result['pass_held'] or not item['safe']:
        raise GuideFailure('No retained cut on withheld outline regions')
    chosen=output/'validation'/('%02d.npz'%result['choice'])
    if digest(chosen)!=item['sha']:
        raise ValueError('Changed trial geometry')
    def replace(key,p,r):
        if key!='scalp':
            return p,r,{}
        with np.load(chosen) as data:
            if data['p'].shape!=p.shape:
                raise ValueError('Changed scalp roots')
            pigment=folder/'taper.npy'
            np.save(pigment,data['c'])
            cfg['optical_scene']['filament']['scalp'].update(file=str(pigment.relative_to(CP)),sha=digest(pigment))
            return data['p'],data['r'],item
    return dict(**revise(parent,folder,cfg,replace),selection=result['choice'],
        study=read(output/'solver.json'),registration=read(output/'alignment.json'),
        evidence='All taper parameters are inferred, only visible parts of the haircut have image support.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    view=selected()[0]
    output=folder/'outline'
    inspect=reader(output,view)
    a,b=[inspect(p/'matched.png') for p in (parent,folder)]
    trial=read(output/'selection.json')
    diag=consistency(parent,folder,before,after,['hair'])
    return reliable(a,b,trial,diag),dict(**diag,metrics=[a,b],bracket_verified=trial['pass_held'])


if __name__=='__main__':
    import sys
    from .surface_pass import search
    parent=WORK/read(WORK/'reflection_colour.json')['best']
    reason='' if 'scalp' in read(parent/'params.json').get('optical_scene',{}).get('filament',{}) else 'No registered scalp system'
    search(sys.modules[__name__],'reflection_colour','crown_fit','p138_taper',
           'front bare_front left45 right45 left90 right90 back',reason,errors=(GuideFailure,))
