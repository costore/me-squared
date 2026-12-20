"""Estimate limited labiomental relief along camera rays using signed Cycles probes."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from .regions import smooth

OPT=read(ROOT/'configs/mentum.json')


def field(p,cam,skin=None,opt=OPT):
    """Compact millimetre support in head coordinates, excluding the oral cavity."""
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():
        raise ValueError('Unregistered chin surface')
    x,y,z=p.T
    def weight(x,limit):
        a,b=opt['bounds'][limit]
        return smooth((x-a)/(b-a))
    support=weight(y,'lip')*weight(y,'inferior')*weight(abs(x),'lateral')*weight(z,'front')
    if skin is not None:
        support*=skin
    vectors=p-cam.origin
    vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
    basis=[]
    for a,b,s,t in opt['centres_mm']:
        radius=((x-a)/s)**2+((y-b)/t)**2
        basis.append(support*np.exp(-.5*radius))
    return np.stack(basis,axis=1),vectors


def pose(basis,rays,coef,opt=OPT):
    depth=basis@coef
    if (depth.shape!=(len(basis),) or not np.isfinite(depth).all() or
            np.max(abs(depth))>opt['max_mm']+1.e-6):
        raise ValueError('Chin relief beyond fitted support')
    return rays*depth[:,None]


def chart(n,h):
    if not n>0 or not 0.<h<1.:
        raise ValueError('Expected independent submillimetre pairs')
    pairs=np.zeros((1+2*n,n))
    pairs[1::2]=np.eye(n)*h
    pairs[2::2]=-pairs[1::2]
    return pairs


def check_displacement(p,q,cam,motion,opt=OPT):
    if motion.shape!=p.shape or not np.isfinite(motion).all():
        raise ValueError('Unexpected surface deformation')
    magnitude=np.linalg.norm(motion,axis=1)
    peak=magnitude.max()
    if peak>opt['max_mm']+1.e-5:
        raise ValueError('Chin depth exceeds configured limit')
    error=np.linalg.norm(cam.project(p)-cam.project(p+motion),axis=1).max()
    if error>1.e-4:
        raise ValueError('Depth correction changed registration projection')
    index=q[np.any(magnitude[q]>1.e-8,axis=1)]
    a=index.ravel()
    b=np.roll(index,-1,1).ravel()
    slope=np.linalg.norm(motion[a]-motion[b],axis=1)/np.maximum(1.e-8,np.linalg.norm(p[a]-p[b],axis=1))
    if slope.max(initial=0.)>opt['max_slope']:
        raise ValueError('Chin depth slope too steep')
    return dict(peak_mm=float(peak),worst_px=float(error),slope=float(slope.max(initial=0.)),
                active=int((magnitude>.0001).sum()))


def region(view,opt=OPT):
    s=opt['support']
    px=view['row']['face_width_px']/710.
    mouth=np.asarray(view['ann']['lip_lower'])
    left=(mouth[0,0]+mouth[-1,0])*.5
    y0=mouth[:,1].max()
    h,w=view['rgb'].shape[:2]
    half=s['x']+s['pad']
    a=max(0,int(left-px*half))
    c=min(w,int(left+px*half)+1)
    b=max(0,int(y0+px*(s['top']-s['pad'])))
    d=min(h,int(y0+px*(s['bottom']+s['pad']))+1)
    y,x=np.mgrid[b:d,a:c]
    radius=abs(x-left)/px
    below=(y-y0)/px
    fuzz=s['fuzz']
    weight=smooth((s['x']-radius)/fuzz)*smooth((below-s['top'])/fuzz)
    weight*=smooth((s['bottom']-below)/fuzz)
    tile=max(6,round(9.5*px))
    held=((x//tile+2*(y//tile))%5==2)
    return list(map(int,(a,b,c,d))),weight.astype('f'),held


def cage(src):
    from .camera import Camera
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    with np.load(CP/'04_surface/view0_level1.npz') as z:
        v=z['v'].astype('d')+np.load(src/'delta.npy')
        q=z['q']
    skin=np.zeros(len(v),bool)
    skin[q[:11144*4].ravel()]=True
    return v,q,skin,cam


def controls(src,values,opt=OPT):
    from .coverage import read_hair
    p,q,skin,cam=cage(src)
    basis,rays=field(p,cam,skin,opt)
    moves=np.array([pose(basis,rays,z,opt) for z in values],'f')
    safety=[check_displacement(p,q,cam,u,opt) for u in moves]
    data={'moves':moves}
    for key in ['beard','vellus','scalp','brows','lashes']:
        guide=read_hair(src,key)[0][:,0]
        g,r=field(guide,cam,None,opt)
        if key not in ('beard','vellus') and g.max()>.000001:
            raise ValueError('Lip relief reached a non-chin attachment')
        if np.max(abs(g@values.T))>opt['max_mm']+.001:
            raise ValueError('Overextended root offset')
        data[key+'_basis']=g.astype('f')
        data[key+'_rays']=r.astype('f')
    return data,safety


def exposures(src,view,folder,values,stage='chart',opt=OPT,cpu=False):
    from .runtime import blender
    from .waterline import border
    from .production_batches import on
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'probes.npz'
    data,safety=controls(src,values,opt)
    if not path.exists():
        tmp=folder/'probes.temp.npz'
        np.savez_compressed(tmp,**data)
        tmp.replace(path)
    with np.load(path) as z:
        for k,x in data.items():
            if not np.array_equal(z[k],x):
                raise ValueError('Chin measurement controls changed')
    size=list(view['rgb'].shape[1::-1])
    rect=region(view,opt)[0]
    plan=folder/'plan.json'
    parent=src/'portrait.blend'
    record=dict(version=src.name,scene=digest(parent),variants=digest(path),safety=safety,
                study=dict(coefficients=values.tolist(),neutral=0),size=size,resolution=100,
                safety_mm=opt['max_mm'],rect=rect,border=list(border(rect,size)),
                worker=[digest(ROOT/'scripts'/(name+'.py')) for name in ('probe_head','probe_mentum')],**opt[stage])
    if not plan.is_file():
        write(plan,record)
    if record!=read(plan):
        raise ValueError('Chin measurements require a new directory')
    report=folder/'plate.json'
    if not report.is_file():
        blender('Ray constrained '+stage,'probe_mentum',folder,file=parent,log=folder/'cycles.log')
    meta=read(report)
    proof=folder/'verification.json'
    check=read(proof)
    if (meta['measured']!=digest(proof) or meta['plan']!=digest(plan) or meta['seed']!=record['seed'] or
            check['plan']!=meta['plan'] or not check['restored'] or check['groom']!=5 or
            len(check['images'])!=len(values)):
        raise ValueError('Chin registration incomplete')
    devices=set()
    for i,sha in enumerate(check['images']):
        p=folder/('%02d.png'%i)
        row=read(p.with_suffix('.json'))
        if row['image']!=sha or row['plan']!=meta['plan'] or digest(p)!=sha:
            raise ValueError('Chin exposure changed')
        devices.add(row['device'])
    if len(devices)!=1:
        if cpu:
            raise ValueError('Inconsistent traversal backend')
        with on('CPU'):
            return exposures(src,view,folder/'cpu',values,stage,opt,True)
    return folder


def solve(target,plates,w,px,opt=OPT):
    """Robust local linearization with an even-response penalty for unstable hair shadows."""
    from .goatee import lowpass
    s=opt['prior']
    if (target.shape!=w.shape or plates.shape[1:]!=w.shape or len(plates)<3 or len(plates)%2!=1 or
            w.sum()<120. or np.any(w<0.) or px<=0.):
        raise ValueError('Expected paired signed response measurements')
    radius=s['radius_px']*px
    t=lowpass(target-plates[0],w,radius)
    central=(plates[1::2]-plates[2::2])/(2.*opt['epsilon_mm'])
    j=np.stack([lowpass(x,w,radius) for x in central],-1)
    bias=.5*(plates[1::2]+plates[2::2])-plates[0]
    noise=np.sqrt(np.mean([lowpass(z,w,radius)**2 for z in bias],axis=0))
    uncertainty=s['noise']**2
    fit=w/(1.+noise**2/uncertainty)
    fit/=fit.sum()
    n=j.shape[-1]
    sensitivity=np.sqrt(np.sum(fit[:,:,None]*j**2,axis=(0,1)))
    if not np.isfinite(j).all() or sensitivity.max()<s['sensitivity']:
        raise ValueError('Insufficient signed shape response')
    x=np.zeros(n)
    design=j.reshape(-1,n).astype('d')
    delta=t.ravel()
    prior=s['regularizer']*(1.+(s['sensitivity']/np.maximum(1.e-6,sensitivity))**2)
    for _ in range(s['iters']):
        e=delta-design@x
        weight=fit.ravel()/np.sqrt(1.+e**2/uncertainty)
        lhs=design.T*weight
        x=np.linalg.solve(lhs@design+np.diag(prior),lhs@delta)
    loss=lambda e:float(np.average(abs(e),weights=fit.ravel()))
    return x,dict(original=loss(delta),predicted=loss(delta-design@x),coefficients_mm=x.tolist(),
                  sensitivity=sensitivity.tolist(),nonlinear=float(np.average(noise,weights=w)))


def constrain(coef,basis,rays,p,q,cam,opt=OPT):
    disp=rays*(basis@coef)[:,None]
    a=q.ravel()
    b=np.roll(q,-1,1).ravel()
    slope=np.linalg.norm(disp[a]-disp[b],axis=1)/np.maximum(1.e-8,np.linalg.norm(p[a]-p[b],axis=1))
    rate=max(abs(coef).max()/opt['step_mm'],np.linalg.norm(disp,axis=1).max()/opt['max_mm'],
             slope.max()/opt['max_slope'])
    result=coef/max(1.,rate/.985)
    check_displacement(p,q,cam,pose(basis,rays,result,opt),opt)
    return result


def measure(goal,current,w,held,px):
    from .goatee import lowpass
    from .beard_cut import discrepancy
    splits={}
    for label,mask in [('fit',~held),('held',held)]:
        weight=w*mask
        score=discrepancy(goal,current,weight,px)
        low=lowpass(goal-current,weight,8.*px)
        broad=float(np.average(abs(low),weights=weight))
        splits[label]=dict(score,broad=broad,score=score['loss']+broad*1.25)
    return splits


def improved(a,b,opt=OPT):
    g=opt['gates']
    for split in ('fit','held'):
        x,y=a[split],b[split]
        if y['score']>=g[split]*x['score']:
            return False
        if not all(y[key]<=x[key]*g[key]+1.e-6 for key in g if key not in ('fit','held')):
            return False
    return True


def assess(rows,opt=OPT):
    if len(rows)<2:
        raise ValueError('No challenger')
    index=min(range(len(rows)),key=lambda i:rows[i]['fit']['score'])
    return dict(index=index,accepted=bool(index!=0 and improved(rows[0],rows[index],opt)))


def frames(path,count,crop):
    from .feedback import load_rgb
    from .transport import LUMA
    return np.stack([load_rgb(path/('%02d.png'%i))[crop]@LUMA for i in range(count)])


def proposals(src,goal,plates,weight,px,opt=OPT):
    p,q,skin,cam=cage(src)
    basis,rays=field(p,cam,skin,opt)
    values=[np.zeros(basis.shape[1])]
    origin=[dict(control=True)]
    records=[]
    for profile,(noise,penalty,radius) in enumerate(opt['fit']):
        prior=dict(opt['prior'],noise=noise,regularizer=penalty,radius_px=radius)
        estimate,report=solve(goal,plates,weight,px,dict(opt,prior=prior))
        records.append(dict(report,prior=prior))
        for scale in opt['steps']:
            coef=constrain(scale*estimate,basis,rays,p,q,cam,opt)
            if min(np.linalg.norm(coef-z) for z in values)<.009:
                continue
            values.append(coef)
            origin.append(dict(profile=profile,scale=scale))
    if len(values)<2:
        raise ValueError('Estimated depth response below the resolution of the trials')
    return np.stack(values),dict(fits=records,variants=origin)


def study(src,view,lab,opt=OPT):
    from .transport import LUMA
    box,w,h=region(view,opt)
    a,b,c,d=box
    area=np.s_[b:d,a:c]
    px=view['row']['face_width_px']/710.
    goal=view['rgb'][area].astype('f')/255.@LUMA
    design=chart(len(opt['centres_mm']),opt['epsilon_mm'])
    observed=exposures(src,view,lab/'chart',design,'chart',opt)
    images=frames(observed,len(design),area)
    values,log=proposals(src,goal,images,w*(~h),px,opt)
    write(lab/'inversion.json',dict(log,values=values,source=digest(observed/'plate.json'),
                                   parameters=opt,version=src.name))
    print('Ray displacements',np.round(values,4),flush=True)
    def check(name,t):
        packet=exposures(src,view,lab/name,t,name,opt)
        if any(read(packet/'plate.json')[k]!=read(observed/'plate.json')[k] for k in ('lens','matrix')):
            raise ValueError('Camera moved during depth search')
        rows=[measure(goal,im,w,h,px) for im in frames(packet,len(t),area)]
        record=dict(assess(rows,opt),trials=t.tolist(),scores=rows,
                   plate=packet.relative_to(lab).as_posix(),sha=digest(packet/'plate.json'))
        print(name,record['index'],record['accepted'],
              np.round([[r[s]['score'] for s in ('fit','held')] for r in rows],6),flush=True)
        write(lab/(name+'.json'),record)
        return record
    screen=check('screen',values)
    idx=screen['index']
    report=dict(source=digest(src/'portrait.blend'),fit=digest(lab/'inversion.json'),
                screen=digest(lab/'screen.json'),index=idx,vector_mm=values[idx].tolist(),ok=False)
    if idx:
        repeat=check('verify',values[[0,idx]])
        report.update(verification=digest(lab/'verify.json'),ok=screen['accepted'] and repeat['accepted'])
    write(lab/'decision.json',report)
    return report
