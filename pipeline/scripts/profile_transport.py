"""Calibrate light sources on the two sides of a cast shadow using measured radiance."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from .transport import LUMA
from .irradiance import display,pseudo_huber,spectrum

WORK=CP/'feedback'
OPT=read(ROOT/'configs/profile-transport.json')


def partition(xy,opt=OPT):
    """Use the same checkerboard in all sampling charts, including crossings."""
    size=opt['cell']
    q=np.asarray(xy)+[6.81,11.2]
    x,y=np.moveaxis(np.floor(q/size).astype('i'),-1,0)
    mask=(x+2*y)%4==0
    # Leave a buffer in the optimizer on all sides of held-out cells.
    margin=np.minimum(q%size,size-q%size)
    focus=~mask&(margin.min(-1)>opt['guard'])
    return focus,mask


def differences(mask,offsets,distances):
    pairs=[]
    ids=np.arange(mask.size).reshape(mask.shape)
    for distance in distances:
        step=max(1,round(distance/np.mean(np.diff(offsets))))
        if step>=len(offsets):
            continue
        ok=mask[:,step:]&mask[:,:-step]
        pairs.append(np.stack((ids[:,:-step][ok],ids[:,step:][ok])))
    if not pairs:
        return (np.empty(0,'i'),np.empty(0,'i'))
    return tuple(np.concatenate(pairs,axis=1))


def objective(part,pressure,opt=OPT):
    A=np.ascontiguousarray(part['response'][:,:,part['active']],dtype='d')
    start=np.asarray(part['start'],'d')
    goal=np.asarray(part['target'],'d')
    gamma=part['gamma']
    i,j=part['edge']
    base=part['surface'][:,None]/3.
    body=pressure*opt['intensity']*part['local']
    w=pressure*opt['gradient']*part['slope']
    n=len(goal)
    nl=A.shape[-1]
    x0=np.r_[np.tile([1.,0.,0.,0.],nl),gamma]
    a,b=opt['gamma_range']
    d=opt['gamma_change']
    limits=([tuple(opt['range'])]+[(-1.,1.)]*3)*nl+[(max(a,gamma-d),min(b,gamma+d))]
    def evaluate(x):
        z=x[:-1].reshape(-1,4)
        power,pull=spectrum(z,opt['tint'])
        contrast=x[-1]
        raw=start+np.einsum('nci,ic->nc',A,power-1.)
        pred,jac=display(raw,contrast,part['exposure'])
        diff=pred-goal
        value,grad=pseudo_huber(diff,base,opt['cutoff'])
        lum=diff@LUMA
        intensity,gi=pseudo_huber(lum,body,opt['cutoff']*1.51)
        gradient,gs=pseudo_huber(lum[j]-lum[i],w,opt['cutoff'])
        grad+=(gi+np.bincount(j,gs,n)-np.bincount(i,gs,n))[:,None]*LUMA
        result=(value+intensity+gradient+opt['penalty']*np.sum((power-1.)**2)
            +opt['tint_penalty']*np.sum(z[:,1:]**2)+opt['gamma_penalty']*(contrast-gamma)**2)
        dp=pull(np.einsum('nci,nc->ic',A,jac*grad)+2.*opt['penalty']*(power-1.))
        dp[:,1:]+=2.*opt['tint_penalty']*z[:,1:]
        dg=-np.sum(grad*pred*np.log(np.maximum(pred,1.e-10)))/contrast+2.*opt['gamma_penalty']*(contrast-gamma)
        return result*1.e5,np.r_[dp.ravel(),dg]*1.e5
    return evaluate,x0,limits


def solve(part,pressure,opt=OPT):
    from scipy.optimize import minimize
    cost,x0,bounds=objective(part,pressure,opt)
    run=minimize(cost,x0,method='L-BFGS-B',bounds=bounds,jac=True,
                 options=dict(maxiter=opt['steps'],maxcor=18,ftol=2.e-10,gtol=1.e-8))
    gain=np.ones((len(part['active']),3))
    gain[part['active']]=spectrum(run.x[:-1].reshape(-1,4),opt['tint'])[0]
    if not np.isfinite(run.fun) or run.fun>cost(x0)[0] or gain.min()<=0.:
        raise ValueError('Invalid lamp response')
    return dict(pressure=pressure,gain=gain,gamma=run.x[-1],initial=cost(x0)[0],final=run.fun,
                steps=run.nit,converged=run.success,termination=str(run.message))


def errors(part,image):
    import cv2 as cv
    def lab(a):
        return cv.cvtColor(np.ascontiguousarray(a[:,None,:],'f'),cv.COLOR_RGB2LAB)[:,0]
    delta=lab(image)-lab(part['target'])
    de=np.linalg.norm(delta,axis=1)
    values={key:de[mask].mean() for key,mask in part.get('masks',{}).items() if mask.any()}
    values['global_de']=np.average(de,weights=part['surface'])
    values['chromatic']=np.average(np.linalg.norm(delta[:,1:],axis=1),weights=part['surface'])
    lum=(image-part['target'])@LUMA*255.
    i,j=part['edge']
    slope=abs(lum[j]-lum[i])
    tone=abs(lum)
    primary=part.get('primary',np.ones(len(tone),bool))
    values.update(intensity=np.average(tone,weights=part['local']*primary),
                  gradient=np.average(slope,weights=part['slope']*primary[i]))
    values['signal']=.55*values['intensity']+.45*values['gradient']
    if 'other' in part:
        values['elsewhere']=np.average(tone,weights=part['other'])
        by=part['label']
        values['sections']=[dict(index=k,count=int((by==k).sum()),samples=int((by[i]==k).sum()),
             intensity=tone[by==k].mean(),gradient=slope[by[i]==k].mean())
             for k in np.unique(by) if k>=0 and (by[i]==k).any()]
    return values


def better(a,b,opt=OPT):
    limits=opt['limits']
    return all(b[k]<=a[k]*limits[k] for k in ('global_de','skin','nose','eyes','chromatic','intensity',
                                                'gradient','signal','elsewhere'))


class Inconclusive(ValueError):
    pass


def layout(regions,ann,opt=OPT):
    import cv2 as cv
    from .practicals import sections
    from .raster import sample
    trace=[dict(polyline=a['path'],width=a['width']) for a in ann['nose_cast_edges']]
    trace+=ann['cast_shadow_bands']
    h,w=regions['head'].shape
    frame=regions['glasses']
    coverage=cv.dilate(frame.astype('uint8'),np.ones((3,3),'uint8'))
    y,x=np.where(regions['head'])
    surface=np.c_[x,y]
    area=partition(surface,opt)
    importance=np.full((h,w),.30)
    for k,p in [('skin',1.32),('eyes',2.04),('forehead',.47),('periocular',.41),('nose',.86),
                ('lips',1.04),('brows',.75),('beard',.22)]:
        if k in regions:
            importance+=regions[k]*p
    importance[frame]*=.12
    rng=np.random.default_rng(opt['seed'])
    parts=[]
    for k,valid in enumerate(area):
        choice=rng.choice(np.flatnonzero(valid),min(valid.sum(),opt['count']),replace=False)
        yy,xx=y[choice],x[choice]
        n=len(xx)
        coords=[surface[choice]]
        weights=[np.zeros(n)]
        labels=[np.full(n,-1)]
        a,b,pairs=[],[],[]
        for index,(mark,wgt) in enumerate(zip(trace,opt['profile_weights'])):
            xy,mask,u,r=sections([dict(mark,strength=1.)],1.)
            selected=partition(xy,opt)[k]& (sample(coverage.astype('f'),xy)<.05)
            selected&=(sample(regions['head'].astype('f'),xy)>.95)
            selected&=(xy[...,0]>1)&(xy[...,1]>1)&(xy[...,0]<w-2)&(xy[...,1]<h-2)
            i,j=differences(selected,u*r[0],opt['widths'])
            if len(i)<8 or selected.sum()<8:
                raise Inconclusive('Insufficient unoccluded profile pixels in one spatial partition')
            reindex=np.cumsum(selected)-1+n
            a.append(reindex[i])
            b.append(reindex[j])
            radius=np.sqrt(mask.flat[i]*mask.flat[j])
            pairs.append(wgt*radius/radius.sum())
            coords.append(xy[selected])
            weights.append(wgt*mask[selected]/mask[selected].sum())
            labels.append(np.full(selected.sum(),index))
            n+=selected.sum()
        all_xy=np.concatenate(coords)
        label=np.concatenate(labels)
        tone=np.concatenate(weights)
        primary=(label>=0)&(label<len(ann['nose_cast_edges']))
        p=np.zeros(n)
        p[:len(xx)]=importance[yy,xx]
        # Use only nasal sections for the primary score. Other shadows are controls.
        i,j=np.concatenate(a),np.concatenate(b)
        slope=np.concatenate(pairs)
        pos=tone*(.27+.73*primary)
        arc=slope*(.27+.73*primary[i])
        m={key:np.r_[r[yy,xx],np.zeros(n-len(xx),bool)] for key,r in regions.items()}
        parts.append(dict(coords=all_xy,label=label,masks=m,surface=p/p.sum(),edge=(i,j),
               local=pos/pos.sum(),slope=arc/arc.sum(),other=tone*(~primary),
               primary=primary))
    return parts


def choose(base,rows,opt=OPT):
    def rank(r):
        fit=r['fit']
        movement=np.mean((np.asarray(r['gain'])-1.)**2)
        return (fit['global_de']/base['global_de']+opt['weight']*fit['signal']/base['signal']
                 +opt['change']*movement)
    return min((r for r in rows if better(base,r['fit'],opt)),key=rank,default=None)


def observations(parent,view,opt=OPT):
    from .evaluate import sample_regions
    from .feedback import load_rgb
    from .raster import sample
    data=layout(sample_regions(view),view['ann'],opt)
    image=view['rgb'].astype('f')/255.
    shot=load_rgb(parent/'matched.png',image.shape[1::-1])
    for part in data:
        part.update(initial=sample(shot,part['coords']),target=sample(image,part['coords']))
    return data,shot


def measure(parent,lab,view,opt=OPT):
    from .regions import linear,blur
    from .incident_layers import pixels
    from .direct_balance import attenuation
    from .raster import sample
    import cv2 as cv
    cv.setNumThreads(5)
    scene=read(parent/'params.json')
    rig=scene['light']['calibrated']
    if rig!=read(lab/'spec.json')['original']:
        raise ValueError('Emitter list changed')
    camera=scene['camera']
    gamma=camera['gamma']
    exposure=camera['exposure']
    parts,shot=observations(parent,view,opt)
    xy=np.concatenate([p['coords'] for p in parts])
    width=view['row']['face_width_px']/710.*opt['smoothing']
    reference=sample(blur(linear(shot**gamma)*2.**(-exposure),width),xy)
    baseline=linear(np.vstack([p['initial'] for p in parts])**gamma)*2.**(-exposure)
    def gradient(key):
        a=pixels(lab/(key+'.exr'))
        scale=np.asarray(a.shape[1::-1])/shot.shape[1::-1]
        return sample(blur(a,width*scale[0]),(xy+.5)*scale-.5)
    response=attenuation(reference,gradient('Combined'),np.stack([
                     gradient(f'Key{i:02d}') for i in range(len(rig))],axis=-1))
    response*=np.clip((baseline+.012)/(reference+.012),.52,1.65)[:,:,None]
    active=np.array([l['position'] is not None for l in rig])
    cursor=0
    for part in parts:
        span=slice(cursor,cursor+len(part['coords']))
        part.update(start=baseline[span],active=active,gamma=gamma,exposure=exposure,response=response[span])
        cursor=span.stop
    return parts


def estimate(part,gamma,gain):
    from .incident_layers import relight
    return display(relight(part['start'],part['response'],gain),gamma,part['exposure'])[0]


def profile(values):
    return np.round([values[k] for k in ('global_de','chromatic','skin','nose','eyes','intensity',
                                            'gradient','elsewhere','signal')],4)


def optimize(parent,lab,view,opt=OPT):
    fit,held=measure(parent,lab,view,opt)
    a,b=[errors(p,p['initial']) for p in (fit,held)]
    print('Training',profile(a),'Validation',profile(b),flush=True)
    details=dict(settings=opt,train=a,held=b,
                 source=digest(parent/'matched.png'),measurement=digest(lab/'groups.json'))
    trials=[]
    series=[]
    for pressure in opt['pressures']:
        solution=solve(fit,pressure,opt)
        series.append(solution)
        for amount in opt['doses']:
            gain=1.+amount*(solution['gain']-1.)
            gamma=fit['gamma']+amount*(solution['gamma']-fit['gamma'])
            cost=errors(fit,estimate(fit,gamma,gain))
            check=errors(held,estimate(held,gamma,gain))
            print('Train' if better(a,cost,opt) else '  -  ',pressure,amount,profile(cost),
                  'Held' if better(b,check,opt) else '  - ',profile(check),flush=True)
            trials.append(dict(fit=cost,held=check,pressure=pressure,amount=amount,gamma=gamma,gain=gain))
        write(lab/'profiles.json',dict(**details,series=series,trials=trials))
    best=choose(a,trials,opt)
    delta=bool(best and better(b,best['held'],opt))
    write(lab/'decision.json',dict(**details,candidate=best,passed=delta))
    return dict(selected=best and [best['pressure'],best['amount']],passed=delta,
                predicted=profile(best['held']) if best else None)


def fresh(parent,lab,opt=OPT):
    file=lab/'decision.json'
    if not file.exists():
        return False
    d=read(file)
    return (d['settings']==opt and d['source']==digest(parent/'matched.png') and
            d['measurement']==digest(lab/'groups.json'))


def proposal(parent,folder,cfg,view):
    """Relight the nose and bridge using actual Cycles emitter paths, matching opposite edges over three widths. Preserve the environment and all surfaces."""
    from .incident_layers import capture
    from .direct_balance import recover
    lab=folder/'radiometry'
    if (lab/'spec.json').exists() and read(lab/'spec.json')['source']!=digest(parent/'portrait.blend'):
        lab=lab/parent.name
    stats=capture(parent,lab,view)
    if not fresh(parent,lab):
        optimize(parent,lab,view)
    doc=read(lab/'decision.json')
    if not doc['passed']:
        raise Inconclusive('No relighting candidate passed spatially disjoint nose and full-face controls')
    bank=cfg['light']['calibrated']
    choice=doc['candidate']
    new=recover(bank,np.asarray(choice['gain']))
    for i,lamp in enumerate(bank):
        if lamp['position'] is None:
            if not np.allclose(choice['gain'][i],1.,atol=1.e-8):
                raise ValueError('Unrequested background illumination change')
            new[i]=lamp
    cfg['camera']['gamma']=choice['gamma']
    cfg['light']['calibrated']=new
    cfg['native']=dict(balance=dict(parent=parent.name,count=len(bank)))
    return dict(solution=doc,source=digest(parent/'portrait.blend'),measured=str(lab.relative_to(folder)),
              additive_error=stats['relative_mae'],scope='Only the fitted reference scene. No change in skin maps.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .complexion import consistency
    from .raster import sample
    parts,shot=observations(parent,selected()[0])
    render=load_rgb(folder/'matched.png',shot.shape[1::-1])
    report={}
    ok=True
    for key,part in zip(('train','held'),parts,strict=True):
        orig=errors(part,part['initial'])
        now=errors(part,sample(render,part['coords']))
        print(key,profile(orig),'to',profile(now),flush=True)
        ok&=better(orig,now)
        report[key]=dict(previous=orig,current=now,passed=better(orig,now))
    extra=consistency(parent,folder,before,after,['nose','eyes','skin','head','glasses'])
    gate=OPT['limits']
    ok=(ok and extra['dino'][1]<extra['dino'][0]*gate['dino'] and
        extra['regional'][1,0]<extra['regional'][0,0]*gate['regional'] and
        extra['aligned'][1]>extra['aligned'][0]-gate['aligned'] and
        after['regions']['skin']['delta_e76']<before['regions']['skin']['delta_e76']*gate['skin'])
    return bool(ok),dict(**report,**extra)


def main():
    from .revision import search
    from .analyze_photos import selected
    parent=WORK/read(WORK/'strand_bundle.json')['best']
    scene=read(parent/'params.json')
    ann=selected()[0]['ann']
    target=ann.get('nose_cast_edges') and ann.get('cast_shadow_bands') and scene['light'].get('calibrated')
    search('strand_bundle','profile_transport','p179_penumbra',proposal,criterion,'front face eye left45 right45',
           '' if target else 'No matched emitter bank and shadow outlines',errors=(Inconclusive,))


if __name__=='__main__':
    main()
