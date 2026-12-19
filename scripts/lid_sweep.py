"""Fit lower lash curvature on the existing follicles with paired full-path renders.

The relative spatial profile is informed by the observations of Kerbiriou,
Avril & Marchal (CGF 2024). No third-party individual lash data is used.
"""
import numpy as np
from .common import CONFIG,ROOT,CP,digest,read,write
from .canthal import fade as smooth

OPT=read(ROOT/'configs/lid-sweep.json')


def measure(v):
    tangent=np.diff(v.astype('d'),axis=1)
    length=np.linalg.norm(tangent,axis=-1)
    direction=tangent/np.maximum(length[:,:,None],1.e-8)
    cosine=np.sum(direction[:,1:]*direction[:,:-1],2)
    turn=np.arccos(np.clip(cosine,-1.,1.)).sum(1)/np.maximum(1.e-8,length.sum(1))
    tips=v[:,-1]-v[:,0]
    angles=np.arctan2(tips[:,0],-tips[:,1])
    gaps=abs(np.diff(np.unwrap(angles)))
    return dict(median_turn=np.median(turn),spread=np.median(gaps),
           turn_rad_per_mm=np.percentile(turn,[5,50,95]),length_mm=np.percentile(length.sum(1),[5,50,95]))


def gesture(p,r,rng,opt):
    """Vary each tangent after it has cleared the skin. Couple adjacent tips only within a small fan."""
    n,m=p.shape[:2]
    roll,variance,bundle,dilation,thin,outwards=opt
    v=p.astype('d')
    edges=np.diff(v,axis=1)
    arc=np.linspace(0.,1.,m)
    s=(.5*(arc[1:]+arc[:-1]))[None]
    # Direction varies along the measured eyelid, including the asymmetric insertion at the corner.
    lateral=np.sign(np.median(p[:,0,0]))
    x=lateral*p[:,0,0]
    u=((x-x.min())/max(.1,np.ptp(x)))[:,None]
    t=smooth((s-.17)/.69)
    active=smooth((s-.17)/.31)
    group=(np.cumsum(rng.random(n)<.3))
    order=np.arange(n)
    center=np.array([order[group==g].mean() for g in group])
    delta=np.clip((center-order)[:,None]*.32,-1.,1.)
    average=rng.normal(size=(1+int(group.max()),1))[group]
    angle=variance*(.73*rng.normal(size=(n,1))+.68*average)
    roll_field=np.clip(roll*(.72+.36*u+.27*rng.normal(size=(n,1))),.035,.62)
    roll_field=roll_field*t-.49*roll_field[:,-1:]*active*(1.-t)
    sweep=lateral*(outwards*(u-.212)+angle+bundle*delta)*active
    x,y,z=edges.transpose(2,0,1)
    y,z=y*np.cos(roll_field)-z*np.sin(roll_field),z*np.cos(roll_field)+y*np.sin(roll_field)
    x,z=x*np.cos(sweep)+z*np.sin(sweep),z*np.cos(sweep)-x*np.sin(sweep)
    d=np.stack([x,y,z],axis=2)
    d*=1.+active[:,:,None]*dilation*np.clip(
             rng.normal(-.46,.91,(n,1,1))+.15*average[:,:,None],-2.1,1.17)
    # Slight variations of the taper help avoid a regular row of equally dark needles.
    width=(1.-thin*arc[None]**.84*np.clip(rng.normal(1.,.51,(n,1)),.23,2.35))*r
    q=np.concatenate([v[:,:1],v[:,:1]+np.cumsum(d,axis=1)],axis=1)
    return q.astype('f'),np.maximum(width,.000035).astype('f')


def motion(p,r,opt,k,count=CONFIG['groom']):
    if len(p)!=2*(count['lash_upper']+count['lash_lower']):
        raise ValueError('Eyelash order or count changed')
    q,h=p.copy(),r.copy()
    if k==0:
        return q,h
    rng=np.random.default_rng(opt['seed'])
    start=0
    for side in 'RL':
        start+=count['lash_upper']
        roi=slice(start,start+count['lash_lower'])
        q[roi],h[roi]=gesture(p[roi],r[roi],rng,opt['rows'][k])
        start+=count['lash_lower']
    return q,h


def describe(points):
    fit={}
    start=0
    for side in 'RL':
        for row in ['upper','lower']:
            end=start+CONFIG['groom']['lash_'+row]
            fit[side+row]=measure(points[start:end])
            start=end
    def aggregate(name):
        return np.mean([fit[side+name]['median_turn'] for side in 'RL'])
    ratio=aggregate('lower')/max(1.e-5,aggregate('upper'))
    return dict(ratio=ratio,spread=np.mean([fit[side+'lower']['spread'] for side in 'RL']),fields=fit)


def select(rows,opt):
    control=rows[0]
    def cost(i):
        item=rows[i]
        if (item['collision'] or not opt['min_ratio']<=item['ratio']<=opt['max_ratio']
            or not opt['minimum_spread']<=item['spread']<=.51 or
            max(item[k]/control[k] for k in ['train','held'])>opt['guard']):
            return 100.
        return (.63*item['train']/control['train']+.37*item['held']/control['held']
             +.061*abs(np.log(item['ratio']/opt['goal_ratio']))
             +.024*abs(np.log(item['spread']/opt['target_spread'])))
    index=min(range(len(rows)),key=cost)
    return index if cost(index)<100. else 0


def band(view,opt):
    from .cilia import region
    from .regions import masks
    from .periocular import bands
    import cv2 as cv
    truth,area,held,rect,px=region(view,opt)
    left,top,right,bottom=rect
    x,outline=bands(masks(view)['eyes'][top:bottom,left:right]>.46)
    y=np.arange(bottom-top)[:,None]
    offset=(y-np.interp(np.arange(right-left),x,outline[1])[None,:])/px
    lateral=np.zeros(right-left,'f')
    lateral[x]=1.
    weight=area*smooth((offset+3.4)/4.6)*smooth((12.-offset)/4.3)*lateral[None,:]
    if (weight*held).sum()<60 or (weight*~held).sum()<60:
        raise ValueError('Insufficient lower-lid evidence')
    return truth,weight,held,rect,px


def metrics(view,opt):
    from .cilia import cap,profile
    from .feedback import load_rgb
    truth,area,held,rect,px=band(view,opt)
    l,t,r,b=rect
    def inspect(path):
        sample=load_rgb(path,view['rgb'].shape[1::-1])[t:b,l:r]
        estimate=cap(sample)
        return dict(train=profile(truth,estimate,area*~held,px),
            held=profile(truth,estimate,area*held,px),
            mae=np.average(abs(estimate-truth),weights=area))
    return inspect,rect


def study(parent,folder,view,opt=OPT):
    from .coverage import read_hair
    from .runtime import blender
    dest=folder/'angle'
    dest.mkdir(exist_ok=True,parents=True)
    p,w=read_hair(parent,'lashes')
    rate,rect=metrics(view,opt)
    # Only the lower portion and associated lashes can change. Restrict the
    # expensive paths to the two eye apertures with the rest of the head intact.
    plan=dict(sha=digest(parent/'portrait.blend'),cfg=opt,box=rect,wh=list(view['rgb'].shape[1::-1]))
    tube=dest/'study.json'
    if tube.is_file() and plan!=read(tube):
        raise ValueError('Lash or camera study source changed')
    write(tube,plan)
    for i in range(len(opt['rows'])):
        file=dest/('%02d.npz'%i)
        if not file.exists():
            a,b=motion(p,w,opt,i)
            np.savez(file,p=a,r=b)
    status=dest/'status.json'
    if not status.exists():
        blender('lower-lashes','probe_cilia',dest,file=parent/'portrait.blend',log=folder/'lash.log')
    doc=read(status)
    if doc['input']!=digest(tube):
        raise ValueError('Outdated macro proof')
    rows=[]
    for i,result in enumerate(doc['rows']):
        path=dest/('%02d.png'%i)
        if (result['image']!=digest(path) or result['variant']!=digest(path.with_suffix('.npz'))):
            raise ValueError('Mismatched diagnostic '+str(path))
        with np.load(path.with_suffix('.npz')) as data:
            record=describe(data['p'])
        rows.append(dict(index=i,**result,**record,**rate(path)))
    chosen=select(rows,opt)
    selection=dict(settings=opt,probes=rows,choice=chosen,
           scope='Shape distribution is an anatomical prior, not ground truth. Alternating longitudinal bands on the same photograph are a local check.',
           reference='Kerbiriou, Avril and Marchal 2024. https://doi.org/10.1111/cgf.15040')
    write(folder/'sweep.json',selection)
    return selection


def proposal(parent,folder,cfg,view):
    """Preserve every follicle and upper lash. Estimate lower-lid lash curvature, taper and fan direction by ray-checked optical sweeps and observed edge contrast."""
    from .lash_fit import revise
    result=study(parent,folder,view)
    choice=result['choice']
    def transform(key,p,r):
        if key!='lashes':
            return p,r,None
        a,w=motion(p,r,OPT,choice)
        return a,w,dict(exit_motion_mm=abs(p[:,:3]-a[:,:3]).max(),
                  displacement_mm=np.linalg.norm(p[:,-1]-a[:,-1],axis=1).max())
    cfg['quality']=OPT['samples']
    return dict(control=result['probes'][0],measured=result['probes'][choice],
                selection=choice,geometry=revise(parent,folder,cfg,transform))


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    score,_=metrics(view,OPT)
    a,b=[score(p/'matched.png') for p in (parent,folder)]
    options=read(folder/'sweep.json')
    choice=options['choice']
    old,new=[options['probes'][i] for i in [0,choice]]
    physical=(choice>0 and not new['collision'] and
        abs(new['ratio']-OPT['goal_ratio'])<abs(old['ratio']-OPT['goal_ratio']) and
        abs(new['spread']-OPT['target_spread'])<abs(old['spread']-OPT['target_spread']))
    delta=[m['regions']['eyes']['delta_e76'] for m in [before,after]]
    guard=(all(b[k]<a[k]*OPT['guard'] for k in a) and delta[1]<delta[0]+.23)
    return physical and guard,dict(eye_color=delta,control=a,measured=b,
        curvature_and_angle=physical,optical_guard=guard)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    search(sys.modules[__name__],'conjunctiva','lower_lash','p114_fans','front eye bare_eye face right45')
