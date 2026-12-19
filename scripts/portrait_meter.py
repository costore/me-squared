"""Fit a compact physical lighting rig with measured spectral Cycles responses."""
import copy
import numpy as np
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/portrait-meter.json')


def arrange(panels,opt=OPT):
    if len(panels)<opt['minimum_panels']:
        raise ValueError('Missing transmitted eye rays')
    bank=dict(opt['set'],Eye=[[p['location'],p['size'],opt['panel_power'],opt['panel_color']] for p in panels])
    result={}
    serial=0
    for role,lamps in bank.items():
        rows=[]
        for xyz,size,watt,color in lamps:
            label=f'Photometry{serial:02d}'
            rows.append(dict(role=role,code=label,xyz=xyz,size=size,watt=watt,color=color,
                             probe_watt=watt/len(lamps)))
            serial+=1
        result[role]=rows
    return result


def decode(anchor,chosen,gain,look,name,opt=OPT):
    if (gain.shape!=(5,3) or not np.isfinite(gain).all() or np.min(gain)<=0. or
            {i['role'] for i in chosen}!={'Softbox','Bounce','Strip','Kicker','Eye'}):
        raise ValueError('Invalid photometric gain')
    rec=copy.deepcopy(anchor)
    rec.pop('bank',None)
    rec.update(name=name,lights={},look=look,exposure=opt['exposure'],environment=opt['ambient'],
               gradient=opt['gradient'])
    for item,value in zip(chosen,gain,strict=True):
        flux=np.asarray(item['color'])*value*item['watt']
        watt=float(np.max(flux))
        tint=(flux/watt).tolist()
        if item['role']=='Eye':
            rec['eyelight']=dict(location=item['xyz'],size=item['size'],color=tint,power=watt)
        else:
            rec['lights'][item['role']]=[item['xyz'],item['size'],watt,tint]
    return rec


def nodes(n):
    return 6.4*np.linspace(0.,1.,n)**3


def display(rgb,lut,gradient=False):
    """Trilinear OCIO display response, derivative with respect to linear RGB."""
    if not np.isfinite(rgb).all() or len(lut.shape)!=4 or lut.shape!=(len(lut),)*3+(3,):
        raise ValueError('Invalid colour samples')
    grid=nodes(len(lut))
    src=rgb.reshape(-1,3)
    low=np.clip(np.searchsorted(grid,src)-1,0,len(lut)-2)
    h=grid[low+1]-grid[low]
    t=np.clip((src-grid[low])/h,0,1)
    x,y,z=low.T
    xw,yw,zw=np.split(t,3,axis=1)
    def row(i,j):
        a=lut[x+i,y+j,z]
        b=lut[x+i,y+j,z+1]
        return a+(b-a)*zw,b-a
    a,da=row(0,0)
    b,db=row(0,1)
    c,dc=row(1,0)
    d,dd=row(1,1)
    u=a+(b-a)*yw
    v=c+(d-c)*yw
    out=(u+(v-u)*xw).reshape(rgb.shape)
    if not gradient:
        return out
    du=da+(db-da)*yw
    dv=dc+(dd-dc)*yw
    g=np.stack([v-u,(b-a)*(1.-xw)+(d-c)*xw,du+(dv-du)*xw],-1)/h[:,None,:]
    g*=((src>=grid[0])&(src<=grid[-1]))[:,None,:]
    return out,g.reshape(rgb.shape+(3,))


def record(rows,anchor,resolution,sha,opt=OPT):
    emitters={r['code']:'Meter • '+r['code'] for r in rows}
    if len(emitters)!=len(rows):
        raise ValueError('Repeated light ID')
    return dict(settings=opt,anchor=anchor,source=sha,resolution=list(resolution),lamps=rows,
                sources=dict(emitters,Ambient='WORLD',Fixed=None))


def responses(lab):
    import cv2 as cv
    probe=lab/'spec.json'
    doc=read(probe)
    n=doc['settings']['grid']
    meta=read(lab/'display.json')
    if digest(probe)!=meta['spec'] or len(meta['lut'])!=len(doc['settings']['looks']):
        raise ValueError('Unverified colour transforms')
    tables=[]
    for i,value in enumerate(meta['lut']):
        file=lab/f'view_{i}.png'
        if digest(file)!=value:
            raise ValueError('Changed OCIO response')
        data=cv.imread(str(file),cv.IMREAD_UNCHANGED)
        if data.dtype!=np.uint16 or data.shape!=(n,n*n,3):
            raise ValueError('Unexpected LUT scale')
        tables.append(data[::-1,:,::-1].reshape(n,n,n,3).astype('d')/65535.)
    return tables


def inspect(lab,spec):
    from .incident_layers import accounting,pixels
    meta=read(lab/'groups.json')
    if read(lab/'spec.json')!=spec or meta['spec']!=digest(lab/'spec.json'):
        raise ValueError('Unverified photometry')
    if list(meta['channels'])!=['Combined',*spec['sources']]:
        raise ValueError('Incomplete metering groups')
    for k,v in meta['channels'].items():
        if v!=digest(lab/(k+'.exr')):
            raise ValueError('Altered group '+k)
    table=responses(lab)
    for cube in table:
        gray=cube[(np.arange(len(cube)),)*3]
        if gray[0].max()>.035 or gray[-1].min()<.86 or np.diff(gray,axis=0).min()<-.001:
            raise ValueError('Unexpected OCIO response curve')
    sums=accounting(pixels(lab/'Combined.exr'),(pixels(lab/(name+'.exr')) for name in spec['sources']),
                    spec['settings']['sum_tolerance'])
    return sums


def capture(src,lab,anchor,resolution,panels,opt=OPT,render=True):
    from .runtime import blender
    rows=[row for block in arrange(panels,opt).values() for row in block]
    spec=record(rows,anchor,resolution,digest(src),opt)
    if (lab/'spec.json').exists() and read(lab/'spec.json')!=spec:
        raise ValueError('Incompatible studio probe')
    if render and not (lab/'groups.json').exists():
        write(lab/'spec.json',spec)
        blender('Studio photometry','probe_softbox',lab,file=src,log=lab/'cycles.log')
    return inspect(lab,spec)


SOLVE=read(ROOT/'configs/studio-fit.json')


def predict(data,gain):
    return data['base']+np.einsum('nck,kc->nc',data['field'],gain)


def objective(data,opt=SOLVE):
    w=np.asarray(data['weight'],float)[:,None]*np.array([.315,.491,.194])
    if not w.sum()>0. or w.min()<0.:
        raise ValueError('No camera samples')
    w/=w.sum()
    knee=opt['knee']
    prior=np.asarray(data.get('prior',np.ones((5,3))))
    ridge=np.asarray(opt['ridge'])[:,None]
    def energy(x):
        gain=x.reshape(5,3)
        rgb,jac=display(predict(data,gain),data['lut'],True)
        err=rgb-data['target']
        center=gain-gain.mean(1,keepdims=True)
        penalty=.5*(np.sum((gain-prior)**2*ridge)+opt['chroma']*np.sum(center**2))
        back=ridge*(gain-prior)+opt['chroma']*center
        mag=np.hypot(err,knee)
        value=np.sum(w*knee*(mag-knee))
        adjoint=np.einsum('nj,njc->nc',w*knee*err/mag,jac)
        grad=np.einsum('nc,nck->kc',adjoint,data['field'])
        return value+penalty,(grad+back).ravel()
    return energy


def tune(data,initial,opt=SOLVE):
    from scipy.optimize import minimize
    start=np.asarray(initial).ravel()
    work=objective(data,opt)
    bounds=np.repeat(np.array(opt['bounds']),3,axis=0)
    solution=minimize(work,start,method='L-BFGS-B',jac=True,bounds=bounds,
               options=dict(maxiter=opt['iterations'],ftol=1.e-11,gtol=2.e-8))
    if not np.isfinite(solution.fun):
        raise ValueError('Divergent lamp calibration')
    return dict(initial=work(start)[0],loss=solution.fun,factor=solution.x.reshape(5,3),
                iterations=solution.nit,converged=bool(solution.success))


def constraint(style,lamps,opt=SOLVE):
    """Enforce the intended position, diffuse direction and photometric range."""
    groups=[k for k,lamp in enumerate(lamps) if lamp['role']=='Eye']
    if not groups or style['key_side'] not in {-1,1}:
        raise ValueError('Missing or invalid eye panel')
    i=groups[style['panel']%len(groups)]
    bound=np.asarray(style['panel_watt'])/lamps[i]['watt']
    if not 0.<bound[0]<bound[1]:
        raise ValueError('Invalid eye light power')
    return dict(opt,bounds=opt['bounds'][:4]+[bound.tolist()],key_side=style['key_side'],selected_eye=i)


def shortlist(data,lamps,n,opt=SOLVE):
    """Initial light placement using a regularized two-power solve on every legal rig."""
    from itertools import product
    groups=[[i for i,k in enumerate(lamps) if k['role']==name]
            for name in ('Softbox','Bounce','Strip','Kicker','Eye')]
    if 'selected_eye' in opt:
        groups[-1]=[opt['selected_eye']]
        groups[0]=[k for k in groups[0] if lamps[k]['xyz'][0]*opt['key_side']>0.]
    choices=np.asarray([q for q in product(*groups) if lamps[q[0]]['xyz'][0]*lamps[q[1]]['xyz'][0]<0.])
    if not len(choices):
        raise ValueError('Missing opposing bounce')
    rgb=np.array([.27,.64,.09])
    lut=data['lut']
    gray=lut[(np.arange(len(lut)),)*3]@rgb
    target=data['target']@rgb
    y=np.interp(np.minimum(.916,target),gray,nodes(len(lut)))-data['base']@rgb
    y=np.minimum(y,2.3)
    weight=np.sqrt(data['weight'])/(.109+np.maximum(0.,y))
    a=np.einsum('nck,c->nk',data['field'],rgb)
    # Express the response in the exact same power units as a single chosen lamp.
    x=np.column_stack([a,-y])*weight[:,None]
    H=x.T@x/np.sum(data['weight'])
    priors=np.clip(data.get('prior',np.ones((5,3))).mean(1),*np.array(opt['bounds']).T)
    r=np.full((len(choices),len(lamps)+1),0.)
    r[np.arange(len(choices))[:,None],choices[:,2:]]=priors[2:]
    r[:,-1]=1.
    i,j=choices[:,:2].T
    ab=H[i,j]
    prior=.0024
    aa=H[i,i]+prior
    bb=H[j,j]+prior
    k=prior-(H[i]*r).sum(1)
    t=prior-(H[j]*r).sum(1)
    f=np.maximum(1.e-10,aa*bb-ab**2)
    u=np.clip((bb*k-ab*t)/f,*opt['bounds'][0])
    v=np.clip((t-ab*u)/bb,*opt['bounds'][1])
    u=np.clip((k-ab*v)/aa,*opt['bounds'][0])
    ids=np.arange(len(r))
    r[ids,i]=u
    r[ids,j]=v
    loss=np.sum((r@H)*r,axis=1)+prior*((1.-u)**2+(1.-v)**2)
    # Let more than one key/fill direction survive for the full nonlinear pass.
    pairs={}
    best=[]
    for q in np.argsort(loss,kind='stable'):
        key=tuple(choices[q,:2])
        if pairs.get(key,0)>=max(2,n//3):
            continue
        pairs[key]=pairs.get(key,0)+1
        row=choices[q]
        best.append(dict(ids=row.tolist(),start=np.repeat(r[q,row,None],3,axis=1),proxy=float(loss[q])))
        if len(best)>=n:
            break
    return best


def points(masks,scale,opt=SOLVE):
    """Disjoint lighting samples. Leave a margin on both sides of every split."""
    import cv2 as cv
    shape=next(iter(masks.values())).shape
    y,x=np.ogrid[:shape[0],:shape[1]]
    box=max(11,int(round(opt['tile_px']*scale)))
    pad=max(1,int(round(opt['pad_px']*scale)))
    held=((x//box)+2*(y//box))%5<2
    st=np.ones((1+pad*2,1+pad*2),'u1')
    rng=np.random.default_rng(opt['seed'])
    parts=[]
    for accept,n in [(~held,opt['fit']),(held,opt['test'])]:
        safe=cv.erode(accept.astype('u1'),st)>0
        mass=np.zeros(shape,'d')
        counts={}
        for label,importance in opt['weights'].items():
            use=masks[label]&safe
            count=int(use.sum())
            counts[label]=count
            if count:
                mass[use]+=importance/count
        if not mass.sum()>0. or (mass>0.).sum()<n:
            raise ValueError('Insufficient light samples')
        mass/=mass.sum()
        idx=rng.choice(mass.size,n,replace=False,p=mass.ravel())
        xy=np.column_stack(np.unravel_index(idx,shape))[:,::-1].copy()
        parts.append(dict(xy=xy,weight=np.full(n,1./n),support=counts))
    return parts


def choose_rig(train,test,lamps,opt=SOLVE):
    ranked=shortlist(train,lamps,opt['retained'],opt)
    def sample(data,ids):
        return dict(data,field=data['field'][:,:,ids])
    for row in ranked:
        data=sample(train,row['ids'])
        row.update(tune(data,row['start'],opt))
    index=min(range(len(ranked)),key=lambda i:ranked[i]['loss'])
    result=ranked[index]
    ids=result['ids']
    gain=result['factor']
    def measure(blob):
        data=sample(blob,ids)
        err=display(predict(data,gain),data['lut'])-data['target']
        return np.average(np.mean(abs(err),axis=1),weights=data['weight'])
    return dict(choice=ids,winner=index,fit=measure(train),test=measure(test),gain=gain,trials=ranked)


def measurements(lab,view,opt=SOLVE):
    from .incident_layers import pixels
    from .raster import sample
    from .evaluate import sample_regions
    from .regions import blur
    spec=read(lab/'spec.json')
    lamps=spec['lamps']
    w,h=spec['resolution']
    px=view['row']['face_width_px']/710.
    parts=points(sample_regions(view),px,opt)
    xy=np.concatenate([q['xy'] for q in parts])
    sigma=opt['radiance_blur_px']*px
    def gather(name):
        pic=pixels(lab/(name+'.exr'))
        ratio=np.asarray(pic.shape[1::-1])/[w,h]
        return sample(blur(pic,sigma*ratio[0]),(xy+.5)*ratio-.5)
    base=gather('Fixed')+gather('Ambient')
    fields=np.stack([gather(k['code'])*(k['watt']/k['probe_watt']) for k in lamps],axis=-1)
    photo=sample(blur(view['rgb'].astype('f')/255.,sigma),xy)
    offset=0
    for part in parts:
        sl=slice(offset,offset+len(part['xy']))
        q=part['xy']
        part.update(base=base[sl].astype('d'),field=fields[sl].astype('d'),photo=photo[sl].astype('d'),
                    coord=np.clip((q[:,0]-view['pts'][1,0])/(355.*px),-1.,1.))
        offset=sl.stop
    return parts


def desired(source,style,lut):
    goal=source['photo']
    y=goal@np.array([.27,.64,.09])
    # Low-frequency studio contrast and fill. No pixel correction is ever
    # applied to a rendered image, texture or the observed photograph.
    level=(goal-.44)*style['contrast']+.44
    illum=1.-source['coord']*style['side']
    tone=level*illum[:,None]*style['tint']+style['luminance']+style['toe']*((1.-y)**3)[:,None]
    prior=np.ones((5,3))
    prior[-1]=style['iris_gain']
    return dict(source,target=np.clip(tone,.004,.988),lut=lut,prior=prior)


def solve(lab,view,opt=SOLVE):
    doc=read(lab/'spec.json')
    lut=responses(lab)
    parts=measurements(lab,view,opt)
    answer=[]
    for i,style in enumerate(opt['views']):
        idx=style['look']
        look=doc['settings']['looks'][idx]
        train,test=[desired(s,style,lut[idx]) for s in parts]
        res=choose_rig(train,test,doc['lamps'],constraint(style,doc['lamps'],opt))
        profile=recreate(i,doc,style,res,opt)
        answer.append(dict(profile=profile,measured=res))
        print(profile['name'],res['choice'],*[round(res[k],6) for k in ['fit','test']],flush=True)
    summary=dict(rows=answer,support=[p['support'] for p in parts],design=opt,
                 groups=digest(lab/'groups.json'),color=digest(lab/'display.json'))
    write(lab/'solutions.json',summary)
    return [r['profile'] for r in read(lab/'solutions.json')['rows']]


def recreate(i,doc,style,result,opt=SOLVE):
    lamps=doc['lamps']
    cfg=constraint(style,lamps,opt)
    ids=result['choice']
    rows=result['trials']
    if (not rows or len(ids)!=5 or not np.isfinite([result['fit'],result['test']]).all() or
          not np.isfinite([r['loss'] for r in rows]).all() or
          any(not 0<=k<len(lamps) for k in ids) or
          [lamps[k]['role'] for k in ids]!=['Softbox','Bounce','Strip','Kicker','Eye'] or
          lamps[ids[0]]['xyz'][0]*cfg['key_side']<=0. or lamps[ids[1]]['xyz'][0]*cfg['key_side']>=0. or
          ids[-1]!=cfg['selected_eye'] or result['winner']!=np.argmin([r['loss'] for r in rows])):
        raise ValueError('Inconsistent placement results')
    row=rows[result['winner']]
    g=np.asarray(result['gain'])
    lo,hi=np.asarray(cfg['bounds']).T
    if (ids!=row['ids'] or not np.array_equal(row['factor'],g) or g.shape!=(5,3) or
          (g<lo[:,None]-1.e-7).any() or (g>hi[:,None]+1.e-7).any()):
        raise ValueError('Uncalibrated light power')
    chosen=[lamps[k] for k in ids]
    look=doc['settings']['looks'][style['look']]
    profile=decode(doc['anchor'],chosen,g,look,'metered_%02d'%(i+1),doc['settings'])
    new_lens=style['lens']
    distance=.088+(profile['distance']-.088)*(new_lens/profile['lens'])
    profile.update(distance=distance,lens=new_lens)
    return profile


def profiles(src,base,anchor_options,panels,render=False):
    from .studio_reflex import OPT as directions
    if not panels:
        return []
    anchor=next(p for p in anchor_options if p['name']==directions['anchor'])
    lab=base/'photometry'
    cam=read(CP/'03_relief/fit.json')['cameras'][0]
    capture(src,lab,anchor,[cam['width'],cam['height']],panels,render=render)
    proof=lab/'solutions.json'
    if render and not proof.exists():
        from .analyze_photos import selected
        solve(lab,selected()[0])
    results=read(proof)
    if (results['groups']!=digest(lab/'groups.json') or results['color']!=digest(lab/'display.json') or
          results['design']!=SOLVE or len(results['rows'])!=len(SOLVE['views'])):
        raise ValueError('Studio response belongs to another calibration')
    doc=read(lab/'spec.json')
    schedule=[]
    for i,entry in enumerate(results['rows']):
        data=recreate(i,doc,SOLVE['views'][i],entry['measured'])
        if data!=entry['profile']:
            raise ValueError('Modified lighting rig')
        schedule.append(data)
    return schedule
