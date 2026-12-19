"""Radiometry of a wet eye behind spectacles, calibrated on true ray paths."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import cv2 as cv
import numpy as np
from .common import CP,ROOT,digest,read,write
from .feedback import WORK,load_rgb
from .transport import LUMA
from .window_fit import project as local_xy

OPT=read(ROOT/'configs/wet-reflections.json')
BASE=CP/'36_returns'
TISSUES=['Sclera.R','Sclera.L','Iris.R','Iris.L']


def angular_basis(p,d,kind,angle,card):
    """Small roughness approximation used only to shortlist emitting areas.

    Include the image due to both lens faces and the underlying cornea.
    Absolute powers will be measured in the actual path tracer.
    """
    uv=local_xy(p,d,card)
    feather=np.asarray([.0019,.0037,.0066])[kind]
    half=np.array(card['size'])*(.5-card['mullion'])
    window=np.clip(.5+(half[None]-abs(uv))/(2.*feather[:,None]),0.,1.)
    base=np.where(kind==2,.0247,.03685)
    fresnel=base+(1.-base)*np.maximum(0.,1.-angle)**5
    return np.nan_to_num(np.prod(window,axis=1))*fresnel*np.array([.076,.070,.91])[kind]


def pursue(field,observed,w,limit,threshold):
    """Sparse nonnegative fitting. Exclude correlated directions once explained."""
    from scipy.optimize import nnls
    mass=np.sqrt(w/max(1.e-9,w.sum()))
    A=field*mass[:,None]
    energy=np.sum(A*A,axis=0)
    b=observed*mass
    prior=max(1.e-15,b@b)
    err=prior
    r=b.copy()
    selected=[]
    for _ in range(min(limit,len(energy))):
        scores=np.maximum(.0,A.T@r)**2/np.maximum(energy,1.e-12)
        scores[selected]=0.
        i=int(np.argmax(scores))
        if scores[i]<=max(1.e-15,threshold*prior):
            break
        guess=selected+[i]
        coeff,norm=nnls(A[:,guess],b)
        if norm**2>err-threshold*prior:
            break
        selected=[k for k,y in zip(guess,coeff,strict=True) if y>1.e-8]
        r=b-A[:,guess]@coeff
        err=norm**2
    return selected


def supported_peak(photo,image,weight,px):
    def smooth(field,s):
        return cv.GaussianBlur(field,(0,0),s*px,borderType=cv.BORDER_REFLECT)
    def band(signal,s):
        return smooth(signal*weight,s)/np.maximum(1.e-7,smooth(weight,s))
    diff=photo-image
    response=band(diff,.684)-.66*band(diff,4.61)+.214*np.maximum(.0,band(photo,.758)-band(photo,2.73))
    return np.maximum(response,0.)*(weight>0.)


def screen_fields(region,rings):
    y,x=np.ogrid[:region.shape[0],:region.shape[1]]
    def coverage(u,v,r):
        q=((x-u)**2+(y-v)**2)/r**2
        return region*(.89*np.exp(-.68*q)+.06*np.exp(-.12*q))
    return np.stack([coverage(*row) for row in rings])


def masks(view,opt=OPT):
    from .regions import masks as photo_regions
    from .window_fit import selection
    broad,box,_,px=selection(view)
    lid=photo_regions(view)['eyes']
    rings=[item['observed'] for item in read(CP/'06_features/fit.json')['eyes']]
    cores=screen_fields(lid,rings).astype('f')
    w=np.maximum.reduce(broad)+1.35*np.max(cores,axis=0)
    y,x=np.ogrid[:w.shape[0],:w.shape[1]]
    n=opt['training_box']
    reserved=(((x//n)+2*(y//n))%5)==3
    return dict(weight=w,broad=np.array(broad),cores=cores,box=box,held=reserved,px=px)


def seeds(positive,xy,p,d,k,which,w,opt=OPT):
    x,y=xy.T
    # Generate peaks only from the training support. A physically attainable
    # narrow highlight may reflect from a different interface in each eye.
    score=positive[y,x]*np.sqrt(w[y,x])
    for side in [0,1]:
        for family in (2,0,1):
            usable=(k==family)&(which==side)&(score>.0109)
            idx=np.where(usable)[0]
            grouped=[]
            for i in idx[np.argsort(-score[idx])]:
                if any(np.linalg.norm(xy[i]-u)<opt['spacing_in_pixels'] for u in grouped):
                    continue
                grouped.append(xy[i])
                loc=p[i]+opt['distance']*d[i]
                if loc[1]>-.17:
                    continue
                widths=opt['corneal_radius' if family==2 else 'coating_radius']
                for width in widths:
                    for ratio in opt['ratios']:
                        if ratio==1. and width>widths[0]:
                            continue
                        for deg in ([0] if ratio==1. else opt['tilt_deg']):
                            yield dict(location=loc.tolist(),tilt=float(np.deg2rad(deg)),panes=[1,1],
                                 size=[width,width*ratio],mullion=.017,interface=family,
                                 eye=side,group=len(grouped),color=[1.,1.,1.],radiance=opt['level'])
                if len(grouped)>=opt['seed_points']:
                    break


def propose_lights(view,parent,folder,opt=OPT):
    from scipy.spatial import cKDTree
    signals=masks(view,opt)
    image=load_rgb(parent/'matched.png',view['rgb'].shape[1::-1])
    photo=view['rgb'].astype('f')/255.
    w=signals['weight']*(~signals['held'])
    peak=supported_peak(photo@LUMA,image@LUMA,w,signals['px'])
    paths=np.load(folder/'specular.npy')
    sites=paths[:,2:4].astype('i')
    use=w[sites[:,1],sites[:,0]]>.006
    xy=sites[use]
    _,indices,rows=np.unique(xy,axis=0,return_index=True,return_inverse=True)
    rows=rows.ravel()
    x,y=xy[indices].T
    args=paths[use]
    p,d=args[:,4:7].astype('d'),args[:,7:10].astype('d')
    k,which=args[:,1].astype('i'),args[:,0].astype('i')
    cos=args[:,-1]
    # A common direction at finite distance yields different hit points on the
    # lens and cornea. Use a spatial query only for conservative pruning.
    end=p+d*opt['distance']
    tree=cKDTree(end)
    pool=[]
    vectors=[]
    for card in seeds(peak,xy,p,d,k,which,w,opt):
        radius=.59*np.hypot(*card['size'])+.079
        q=tree.query_ball_point(card['location'],radius)
        q=np.asarray(q,dtype='i')
        response=angular_basis(p[q],d[q],k[q],cos[q],card)
        pred=np.bincount(rows[q],response,minlength=len(x))
        if (pred>1.e-4).sum()<3:
            continue
        pool.append(card)
        vectors.append(pred)
    if not pool:
        return [],signals,0
    A=np.stack(vectors,1)
    keep=pursue(A,peak[y,x],w[y,x],opt['max_additions'],opt['minimum_improvement'])
    return [pool[i] for i in keep],signals,len(pool)


def acquire(parent,view,folder,opt=OPT):
    from .runtime import blender
    folder.mkdir(exist_ok=True,parents=True)
    src=parent/'portrait.blend'
    if not (folder/'trace.json').is_file():
        from .assembly import headless
        headless('Probe optical paths',src,['scripts/probe_glass.py'],folder/'optics.log',args=(folder,))
    source=read(folder/'trace.json')
    if source['hash']!=digest(folder/'specular.npy') or source['scene']!=digest(src):
        raise ValueError('Different ocular response')
    target=folder/'bank.json'
    if not target.exists():
        chosen,signals,pool=propose_lights(view,parent,folder,opt)
        cfg=read(parent/'params.json')
        base=cfg['optical_scene']['detailed']['window']
        write(target,dict(old=base['panels'],added=chosen,candidates=pool,roughness=base['roughness'],
           opt=opt,box=signals['box'],resolution=view['rgb'].shape[1::-1],
           tissue=TISSUES,scene=source['scene'],camera=cfg['camera']))
    job=read(target)
    if job['opt']!=opt or job['scene']!=digest(src):
        raise ValueError('Changed radiance plan')
    dst=folder/'capture.json'
    if not dst.exists():
        blender('Incident radiance','probe_incidence',folder,file=src,log=folder/'transport.log')
    if read(dst)['plan']!=digest(target):
        raise ValueError('Incorrect spectral bracket')
    return job


def coating(x,data,damp):
    from .irradiance import display,pseudo_huber
    power=x.reshape(-1,3)
    delta=power-data['w0']
    camera=data['camera']
    flux=data['origin']+np.einsum('hwci,ic->hwc',data['basis'],delta)
    rgb,slope=display(flux,camera['gamma'],camera['exposure'])
    w=data['w']
    v=w/w.sum()
    support=(w>0.).astype('d')
    diff=rgb-data['target']
    y=diff@LUMA
    scale=3.1*data['px']
    def filt(f):
        return cv.GaussianBlur(f,(0,0),scale,borderType=cv.BORDER_REFLECT)
    denominator=np.maximum(.015,filt(support))
    local=y-filt(y*support)/denominator
    pixel,da=pseudo_huber(diff,v[:,:,None]/3.,.071)
    detail,db=pseudo_huber(local,v,.057)
    # Explicit transpose of a normalised blur with missing validation tiles.
    db=db-support*filt(db/denominator)
    chroma,dc=pseudo_huber(diff-y[:,:,None],v[:,:,None]/3.,.035)
    dk=dc-np.sum(dc,axis=2)[:,:,None]*LUMA
    extra=np.maximum(y-.115,0.)
    peak=.32*np.sum(extra*extra*v)
    dy=1.97*db+.64*extra*v
    derivative=da+.72*dk+dy[:,:,None]*LUMA
    grad=np.einsum('hwci,hwc->ic',data['basis'],derivative*slope)
    n=data['material']
    plan=np.ones((len(delta),1))
    plan[len(delta)-n:]=29.
    centered=delta-delta.mean(1,keepdims=True)
    regular=damp*np.sum(plan*(delta**2+1.87*centered**2))
    grad+=2.*damp*plan*(delta+1.87*centered)
    return pixel+1.97*detail+.72*chroma+peak+regular,grad.ravel()


def settings(job,result,opt=OPT):
    lamps=job['old']+job['added']
    n=len(lamps)
    if (result.shape!=(n+len(job['tissue']),3) or not np.isfinite(result).all()
            or np.min(result)<0 or np.max(result[:n])*opt['level']>opt['max_radiance']+.0001):
        raise ValueError('Invalid illumination')
    panels=[]
    for record,rgb in zip(lamps,result[:n],strict=True):
        power=max(rgb)
        if power>.006:
            panels.append(dict(record,color=(rgb/power).tolist(),radiance=power*opt['level']))
    scale={}
    for key,gain in zip(job['tissue'],result[n:],strict=True):
        lo,hi=opt[key.split('.')[0].lower()+'_bounds']
        if gain.min()<lo-1e-6 or gain.max()>hi+1.e-6:
            raise ValueError('Excessive tissue colour fit')
        scale[key]=gain.tolist()
    return dict(panels=panels,roughness=job['roughness']),scale


def guarded(base,trial,opt=OPT):
    gates=opt['gates']
    return bool(trial['loss']<base['loss']*.997 and trial['held']<base['held']*.999 and
            trial['light']<base['light']*gates['bright_ratio'] and
            trial['broad']<=base['broad']*gates['max_broad'] and
            trial['tint']<base['tint']*opt['maximum_tint_ratio'] and
            np.all(np.array(trial['eye'])<np.array(base['eye'])*1.043) and
            trial['clip']<base['clip']+.00074)


def rating(goal,actual,observed):
    from .window_fit import compare
    w=observed['weight']
    px=observed['px']
    def grade(mode):
        return compare(goal,actual,mode,px)
    scores=grade(w)
    result=grade(w*observed['held'])
    parts=[grade(m) for m in observed['broad']]
    pupils=[grade(m) for m in observed['cores']]
    light=lambda s:s['positive_edge']+s['detail']*.35+.217*s['bright_distribution']
    return dict(loss=scores['loss'],held=result['loss'],clip=scores['glare'],tint=scores['chroma'],
           broad=scores['broad'],eye=[s['loss'] for s in parts],light=np.mean([light(s) for s in pupils]),
           highlights=[s['positive_edge'] for s in pupils],iris=[s['loss'] for s in pupils])


def region(view,opt=OPT):
    raw=masks(view,opt)
    a,b,c,d=raw['box']
    out=dict(box=np.s_[b:d,a:c],px=raw['px'])
    for k in ('weight','cores','broad','held'):
        out[k]=raw[k][...,b:d,a:c]
    out['goal']=view['rgb'][out['box']].astype('f')/255.
    return out


def physical(raw,tissue):
    """Retain white-light components and avoid treating the lids as pigment."""
    rows=raw.copy()
    n=len(rows)-len(tissue)
    rows[:n]=np.maximum(rows[:n],.27*rows[:n].max(1,keepdims=True))
    for i,label in enumerate(tissue,n):
        if label.startswith('Sclera'):
            y=rows[i].mean()
            rows[i]=np.clip(y+.35*(rows[i]-y),.89,1.08)
    return rows


def denoised_effect(effect):
    """Remove a small denoising floor, suppress isolated samples near ray misses."""
    positive=np.maximum(0.,effect-.00036)
    support=cv.GaussianBlur(positive,(0,0),1.12,borderType=cv.BORDER_REFLECT)
    return np.minimum(positive,1.88*support)


def collect(parent,folder,job,obs,opt=OPT):
    from .practicals import to_linear,to_display
    meta=read(folder/'capture.json')
    a,b,c,d=job['box']
    def frame(index):
        path=folder/('%02d.exr'%index)
        check=meta['frames'][index]
        if check!=dict(scene=meta['plan'],index=index,sha=digest(path)):
            raise ValueError('Incomplete eye exposure')
        result=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        if (result is None or result.shape!=(d-b,c-a,3) or
                not np.isfinite(result).all() or np.max(result)>150.):
            raise ValueError('Divergent specular measurement')
        return np.ascontiguousarray(result[:,:,::-1],dtype='f')
    fixed=frame(0)
    power=[]
    fields=[]
    for i,panel in enumerate(job['old']+job['added']):
        src=panel['radiance'] if i<len(job['old']) else 0.
        power.append(np.array(panel['color'])*src/opt['level'])
        increment=frame(i+1)-fixed
        # The direct emissive response is nonnegative. Suppress tiny signed
        # fluctuations due to path termination and OpenImageDenoise.
        effect=denoised_effect(increment)
        fields.append(effect)
    old=fixed+np.einsum('hwci,ic->hwc',np.stack(fields,-1),np.asarray(power,'f'))
    for name in job['tissue']:
        test=frame(len(power)+1)
        raw=np.maximum((fixed-test)/(1.-opt['probe_multiplier']),0.)
        fields.append(np.minimum(raw,fixed))
        power.append(np.ones(3))
    cam=job['camera']
    actual=load_rgb(parent/'matched.png',tuple(job['resolution']))[obs['box']]
    origin=to_linear(actual,cam['gamma'],cam['exposure'])
    reconstructed=to_display(old,cam['gamma'],cam['exposure'])
    error=np.average(abs(reconstructed-actual).mean(2),weights=obs['weight'])
    if error>.092:
        raise ValueError('Control illuminants do not explain the starting frame')
    w=obs['weight']*(~obs['held'])
    return dict(origin=origin,basis=np.stack(fields,-1),w0=np.array(power),w=w.astype('d'),
                camera=cam,px=obs['px'],target=obs['goal'],material=len(job['tissue']),
                observed=actual,reproduction_error=error)


def optimize(data,job,opt=OPT):
    from scipy.optimize import minimize
    lamps=len(job['old'])+len(job['added'])
    bounds=[(0.,opt['max_radiance']/opt['level'])]*(lamps*3)
    for tissue in job['tissue']:
        bounds.extend([tuple(opt[tissue.split('.')[0].lower()+'_bounds'])]*3)
    # Ignore empty regions outside the lens support but preserve convolution
    # at its edge. Stack across the row gap between the two crop windows.
    mask=data['w']>.000001
    cols=np.flatnonzero(mask.any(0))
    borders=np.flatnonzero(np.diff(cols)>2)
    if len(borders):
        margin=round(13.*data['px'])+3
        k0=borders[np.argmax(np.diff(cols)[borders])]
        lo,hi=cols[k0],cols[k0+1]
        if hi>lo+2*margin:
            subset=np.r_[0:lo+margin,hi-margin:mask.shape[1]]
            data=dict(data,**{name:data[name][:,subset].astype('d') for name in ['origin','basis','target','w']})
    for ridge in opt['options']:
        result=minimize(coating,data['w0'].ravel(),args=(data,ridge),jac=True,method='L-BFGS-B',
             bounds=bounds,options=dict(maxiter=opt['max_iterations'],ftol=5.e-12,gtol=2.e-8,maxcor=21))
        if not np.isfinite(result.fun):
            raise ValueError('No bounded reflectance')
        yield ridge,result.x.reshape(-1,3),dict(iterations=result.nit,loss=result.fun,status=str(result.message))


def estimate(data,power):
    from .practicals import to_display
    camera=data['camera']
    flux=data['origin']+np.einsum('hwci,ic->hwc',data['basis'],(power-data['w0']).astype('f'))
    return to_display(np.maximum(flux,0.),camera['gamma'],camera['exposure'])


def choose(parent,view,folder,opt=OPT):
    from .generate_textures import png
    cv.setNumThreads(3)
    job=acquire(parent,view,folder,opt)
    obs=region(view,opt)
    data=collect(parent,folder,job,obs,opt)
    baseline=rating(obs['goal'],data['observed'],obs)
    print('Initial',baseline,'error',data['reproduction_error'],flush=True)
    rows=[]
    for ridge,power,fit in optimize(data,job,opt):
        for scale in opt['shapes']:
            current=physical(scale*power+(1.-scale)*data['w0'],job['tissue'])
            image=estimate(data,current)
            score=rating(obs['goal'],image,obs)
            valid=guarded(baseline,score,opt)
            print('Test',ridge,scale,valid,' '.join('%s=%.5f'%(k,score[k])
                 for k in ['loss','held','broad','tint','light','clip']),flush=True)
            rows.append(dict(power=current,alpha=scale,ridge=ridge,training=fit,score=score,valid=valid))
    choices=[a for a in rows if a['valid']]
    def score(row):
        e=row['score']
        return e['held']+.54*e['loss']+.83*e['light']
    top=min(choices or rows,key=score)
    config,tissue=settings(job,top['power'],opt)
    result=dict(scene=job['scene'],image=digest(parent/'matched.png'),initial=baseline,
                exposure=digest(folder/'capture.json'),reproduction=data['reproduction_error'],
                solutions=rows,best=next(i for i,r in enumerate(rows) if r is top),
                predicted=top['score'],config=config,tissue=tissue,valid=bool(choices),options=opt)
    png(folder/'estimate.png',np.vstack([obs['goal'],data['observed'],estimate(data,top['power'])]))
    write(folder/'prediction.json',result)
    return result


class Unverified(ValueError):
    pass


def apply(cfg,record,opt=OPT):
    if not record['valid'] or not record['config']['panels']:
        raise Unverified('No independent reflection recovery')
    optics=cfg['optical_scene']
    optics['detailed']['window']=record['config']
    for name,gain in record['tissue'].items():
        if name not in TISSUES:
            raise ValueError('Unexpected ocular tissue')
        base=optics['color_gain'][name]
        optics['color_gain'][name]=(np.array(base)*gain).tolist()
    cfg['quality']=opt['samples']


def proposal(parent,folder,cfg,view):
    """Measure shared off-camera highlights on the front, back and corneal interfaces. Fit their powers together with iris and sclera reflectance while retaining the same gaze, corneal curvature and pigmented tissue maps."""
    path=BASE/'prediction.json'
    record=read(path) if path.is_file() else choose(parent,view,BASE)
    if (record['scene']!=digest(parent/'portrait.blend') or record['image']!=digest(parent/'matched.png')
       or record['options']!=OPT or record['exposure']!=digest(BASE/'capture.json')):
        raise ValueError('Changed optical experiment')
    apply(cfg,record)
    return dict(fit=digest(path),subsurface_tint=record['tissue'],prediction=record['predicted'],
                eye_lights=record['config'],interpreted='Low-dimensional room approximation, no eye photograph on a card.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    view=selected()[0]
    obs=region(view)
    values=[rating(obs['goal'],load_rgb(p/'matched.png',view['rgb'].shape[1::-1])[obs['box']],obs)
            for p in (parent,folder)]
    features=consistency(parent,folder,before,after,['eyes','periocular','glasses'])
    gates=OPT['gates']
    ok=(guarded(*values) and features['dino'][1]<features['dino'][0]*gates['dino_guard']
         and features['aligned'][1]>features['aligned'][0]-gates['identity_drop']
         and features['delta_e'][1,0]<features['delta_e'][0,0])
    return bool(ok),dict(full_exposure=values,**features)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    parent=WORK/read(WORK/'postauricular.json')['best']
    cfg=read(parent/'params.json')
    missing=not cfg.get('optical_scene',{}).get('detailed',{}).get('window',{}).get('panels')
    reason='No reliable registered highlights' if missing else ''
    write(BASE/'source.json',dict(source=parent.name,skipped=reason))
    search(sys.modules[__name__],'postauricular','incidence','p132_returns',
           'front bare_front eye bare_eye face right45',reason,errors=(Unverified,))
