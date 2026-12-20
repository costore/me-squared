"""Fit eyelash tip curvature and grouping while keeping the roots under the displaced lids."""
import numpy as np
from .common import CP,ROOT,CONFIG,read,write,digest
OPT=read(ROOT/'configs/lash-arc.json')
WORK=CP/'feedback'


class Indeterminate(ValueError):
    pass


def bend(p,r,controls,seed):
    """Rotate unit tangent vectors. Neighbouring follicles share a perturbation and converge near the tip."""
    curl,sweep,group,calibre,spread=map(float,controls)
    if (not np.isfinite(controls).all() or abs(curl)>30. or abs(sweep)>18. or not
            (0.<=group<=.83 and .6<=calibre<=1.44 and 0.<=spread<=1.)):
        raise ValueError('Unsupported lash change')
    n,k=p.shape[:2]
    if min(n,k)<6 or p.shape!=(n,k,3) or r.shape!=(n,k) or r.min()<=0.:
        raise ValueError('Undefined strand grouping')
    if not np.isfinite(r).all() or r.max()>.062:
        raise ValueError('Invalid input lash calibre')
    rng=np.random.default_rng(seed)
    # Local coordinates always point outwards on the temple axis.
    side=np.sign(p[:,0,0].mean())
    xyz=p.astype('d')*[side,1.,1.]
    order=np.argsort(xyz[:,0,0])
    ranks=np.argsort(order)
    u=ranks[:,None]/max(1.,n-1)
    ids=np.repeat(np.arange(n),rng.integers(2,6,n))[:n][ranks]
    weights=np.bincount(ids)
    def clump(q):
        return (np.bincount(ids,weights=q)/weights)[ids,None]
    delta=np.diff(xyz,axis=1)
    length=np.linalg.norm(delta,axis=-1)
    if length.min()<1.e-6:
        raise ValueError('Collapsed tangent')
    angle=np.arctan2(delta[:,:,0],delta[:,:,2])
    elevation=np.arcsin(np.clip(delta[:,:,1]/length,-1.,1.))
    t=np.linspace(0.,1.,k-1)[None,:]
    def smooth(x):
        y=x.clip(0.,1.)
        return y*y*(3.-2.*y)
    ease=smooth((t-.10)/.63)
    ease[:,:2]=0.
    wiggle=lambda: np.clip(.66*rng.normal(size=n)[ids,None]+.43*rng.normal(size=(n,1)),-1.7,1.7)
    # The displacements are expressed in the local tangent frame, and bounded
    # even for singletons or strongly diverging strands.
    curl_noise=wiggle()
    yaw_noise=wiggle()
    extent=length.sum(1)[:,None]
    x=xyz[:,-1,0]
    y=xyz[:,-1,1]
    dx=np.clip((clump(x)-x[:,None])/extent,-.24,.24)
    dy=np.clip((clump(y)-y[:,None])/extent,-.13,.13)
    angle+=ease*(np.deg2rad(sweep*(.54+u)+spread*9.*yaw_noise)+group*1.31*dx)
    elevation+=ease*(np.deg2rad(curl*(.76+.26*np.sin(np.pi*u))+spread*10.*curl_noise)+group*.97*dy)
    forward=length*np.cos(elevation)
    offsets=np.stack([forward*np.sin(angle),length*np.sin(elevation),forward*np.cos(angle)],axis=-1)
    out=xyz.copy()
    out[:,1:]+=np.cumsum(offsets-delta,axis=1)
    out*=[side,1.,1.]
    width=calibre*(1.+.14*spread*wiggle())
    taper=smooth((np.linspace(0.,1.,k)[None,:]-.13)/.27)
    taper[:,:3]=0.
    rad=r*(1.+(width-1.)*taper)
    # A different accepted parent can have thicker, less densely sampled
    # shafts. Bound each strand's whole gain so its taper remains continuous.
    if np.max(rad)>.062:
        gain=np.full(rad.shape,np.inf)
        np.divide(.061999/r.astype('d')-1.,taper,out=gain,where=taper>0.)
        width=1.+np.minimum(width-1.,np.maximum(0.,gain.min(axis=1,keepdims=True)))
        rad=r*(1.+(width-1.)*taper)
    if np.max(abs(rad))>.062 or not np.isfinite(out).all():
        raise ValueError('Invalid lash calibre')
    return out.astype(p.dtype),rad.astype(r.dtype)


def deform(p,r,index,opt=OPT,count=CONFIG['groom']):
    q,h=p.copy(),r.copy()
    b=0
    if len(p)!=2*(count['lash_upper']+count['lash_lower']) or r.shape!=p.shape[:2]:
        raise ValueError('Changed lash order')
    if index:
        for side in [0,1]:
            for j,key in enumerate(['lash_upper','lash_lower']):
                a,b=b,b+count[key]
                q[a:b],h[a:b]=bend(p[a:b],r[a:b],opt['rows'][index][j],opt['seed']+side*2+j)
    return q,h


def context_from_arrays(ref,top,lower,px,opt=OPT):
    x=np.arange(ref.shape[1])
    size=max(8,round(px*opt['period']))
    block=(x//size)%4
    held=block==1
    guard=max(1,round(opt['guard']*px))
    fit=(~held)&(np.minimum(x%size,size-1-x%size)>=guard)
    if min(a[:,m].sum() for a in (top,lower) for m in (fit,held))<32:
        raise Indeterminate('Insufficient visible lid columns')
    return dict(ref=ref,upper=top,lower=lower,px=px,fit=fit,held=held)


def context(view,opt=OPT):
    from .regions import masks
    from .transport import LUMA
    from .waterline import border
    labels=view['ann'].get('eyelids')
    if not labels or len(labels)!=2:
        raise Indeterminate('Missing traced lid margins')
    px=view['row']['face_width_px']/710.
    wh=list(view['rgb'].shape[1::-1])
    coords=np.concatenate(labels)
    a,b=np.maximum(np.floor(coords.min(0)-px*opt['padding_px']),0.).astype('i')
    c,d=np.minimum(np.ceil(coords.max(0)+px*opt['padding_px']),wh).astype('i')
    roi=np.s_[b:d,a:c]
    frame=masks(view)['frame'][roi].clip(0.,1.)
    top=np.zeros_like(frame)
    bottom=np.zeros_like(frame)
    x,y=np.arange(a,c),np.arange(b,d)[:,None]
    for loop in labels:
        loop=np.asarray(loop,dtype='d')
        i=np.argmax(loop[:,0])
        for part,result,direction in [(loop[:i+1],top,1.),(np.vstack((loop[i:],loop[0]))[::-1],bottom,1.)]:
            if len(part)<3 or np.min(np.diff(part[:,0]))<=0:
                raise Indeterminate('Lid contour does not span the aperture')
            margin=(y-np.interp(x,*part.T)[None,:])/px
            zone=np.exp(-.5*((margin-1.8*direction)/4.4)**2)
            edge=np.clip(np.minimum(x-part[0,0],part[-1,0]-x)/(px*8.),0.,1.)
            result[:]+=zone*edge*(1.-frame)
    rgb=view['rgb'][roi].astype('f')/255.
    box=[int(v) for v in (a,b,c,d)]
    return dict(context_from_arrays(rgb@LUMA,top,bottom,px,opt),crop=roi,
                resolution=wh,box=box,border=border(box,wh))


def evaluate(ctx,image):
    from scipy.ndimage import gaussian_filter1d
    px=ctx['px']
    def blur(x,sigma):
        return gaussian_filter1d(x,sigma*px,axis=0)
    def energy(x):
        return np.sqrt(.00018+blur((x-blur(x,1.05))**2,1.71))
    ref=ctx['ref']
    e=image-ref
    core=blur(e,.69)
    shoulder=blur(e,2.58)
    texture=abs(energy(image)-energy(ref))
    dist=.47*abs(shoulder)+.63*abs(core-shoulder)+.32*abs(e-core)+.48*texture
    doc={}
    for split in ['fit','held']:
        def score(v,mask):
            return float(np.average(v,weights=mask*ctx[split]))
        upper=score(dist,ctx['upper'])
        lower=score(dist,ctx['lower'])
        both=ctx['upper']+ctx['lower']
        doc[split]=dict(error=upper*.57+lower*.43,upper=upper,lower=lower,texture=score(texture,both),
                         shadow=score(abs(shoulder),both))
    return doc


def better(a,b,opt=OPT):
    return all(b[k]<a[k]*opt['gates'][k] for k in ('error','upper','lower','texture','shadow'))


def choose(rows,opt=OPT):
    valid=[i for i,r in enumerate(rows) if r['ok'] and i and better(rows[0]['fit'],r['fit'],opt)]
    return min([0]+valid,key=lambda i:rows[i]['fit']['error'])


def improvement(a,b,opt=OPT):
    return b['ok'] and all(better(a[k],b[k],opt) for k in ('fit','held'))


def options(src,lab,opt=OPT):
    from .coverage import read_hair
    from .lash_origin import audit
    from .anchor import Contact
    p,r=read_hair(src,'lashes')
    lab.mkdir(exist_ok=True,parents=True)
    summary=lab/'summary.json'
    request=dict(source=digest(src/'portrait.blend'),settings=opt)
    if summary.exists():
        doc=read(summary)
        if doc['request']!=request or any(digest(CP/t['file'])!=t['sha'] for t in doc['choices']):
            raise ValueError('The lash volumes have changed')
        return doc['choices']
    skin=Contact.surface(CP/read(src/'params.json')['material']['bake_dir'])
    trials=[]
    for i,row in enumerate(opt['rows']):
        q,h=deform(p,r,i,opt)
        rec=audit(q,h,skin)
        path=lab/f'{i:02d}.npz'
        if not path.is_file():
            temp=path.with_suffix('.partial.npz')
            np.savez(temp,p=q,r=h)
            temp.replace(path)
        with np.load(path) as z:
            if not (np.array_equal(q,z['p']) and np.array_equal(h,z['r'])):
                raise ValueError('Different lash geometry in the current calibration')
        trials.append(dict(file=str(path.relative_to(CP)),index=i,sha=digest(path),wet_limit=opt['max_wet_mm'],
                              row=row,audit=rec,peak_mm=np.linalg.norm(q-p,axis=-1).max()))
    write(summary,dict(request=request,choices=trials))
    return read(summary)['choices']


def expose(src,lab,ctx,choices,samples,seed,opt=OPT,cpu=False):
    from .runtime import blender
    from .optical_series import check
    from .production_batches import on
    from .transport import LUMA
    from .feedback import load_rgb
    p=lab/'plan.json'
    plan=dict(model=digest(src/'portrait.blend'),resolution=ctx['resolution'],border=ctx['border'],
              seed=seed,samples=samples,trials=choices)
    if not p.is_file():
        write(p,plan)
    if read(p)!=plan:
        raise ValueError('Lash exposure settings differ')
    ready=lab/'series.json'
    if not ready.exists():
        blender('Lash curvature','probe_lash_arc','study',lab,file=src/'portrait.blend',log=lab/'cycles.log')
    docs=read(ready)
    if not check(lab,docs):
        if cpu:
            raise ValueError('Mismatched eyelash exposures')
        from .exposure_cache import retain_cpu
        retain_cpu(lab)
        with on('CPU'):
            return expose(src,lab/'cpu',ctx,choices,samples,seed,opt,True)
    rows=[]
    for i,(item,record) in enumerate(zip(choices,docs,strict=True)):
        a=item['audit']
        safe=(not record['geometry']['collision'] and record['geometry']['sha']==item['sha'] and
             a['minimum_cover_mm']>opt['min_cover'] and a['min_visible_fraction']>opt['min_visible']
             and not any(a[k] for k in ('center_exposed','reentry','submerged','partial_cap','risk_margin')))
        image=load_rgb(lab/f'{i:03d}.png')[ctx['crop']]@LUMA
        r=evaluate(ctx,image)
        print('Lash response',i,safe,*[np.round(list(k.values()),6) for k in r.values()],flush=True)
        rows.append(dict(ok=safe,source=item['index'],actual=record['geometry'],**r))
    return dict(rows=rows,backend=docs[0]['device'],acquisition=digest(ready))


def study(src,lab,view,opt=OPT):
    ctx=context(view,opt)
    trials=options(src,lab/'shapes',opt)
    proof=expose(src,lab/'search',ctx,trials,opt['samples'],opt['seed'],opt)
    rows=proof['rows']
    i=choose(rows,opt)
    result=dict(selected=i,initial=proof,verified=False,trial=trials[i])
    if i and improvement(rows[0],rows[i],opt):
        repeat=expose(src,lab/'validate',ctx,[trials[0],trials[i]],opt['confirmation_samples'],opt['seed']+1,opt)
        result.update(confirmation=repeat,verified=improvement(*repeat['rows'],opt))
    write(lab/'solution.json',result)
    return result


def store_trial(folder,cfg,trial):
    import shutil
    path=CP/trial['file']
    if digest(path)!=trial['sha'] or not trial['index']:
        raise ValueError('Missing verified eyelashes')
    with np.load(path) as z:
        p,r=z['p'],z['r']
    source=CP/cfg.get('hair_variant','07_groom')
    dest=folder/'strands'
    dest.mkdir(exist_ok=True)
    groups=read(source/'groom.json')
    for key in groups:
        if key!='lashes':
            shutil.copyfile(source/(key+'.npz'),dest/(key+'.npz'))
    groups['lashes']=dict(count=len(p),mean_radius_mm=r[:,0].mean(),
          length_mm=np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1).mean())
    np.savez(dest/'lashes.npz',positions=p,radii=r)
    write(dest/'groom.json',groups)
    with np.load(folder/'bindings.npz') as z:
        bindings=dict(z)
    bindings['lashes']=np.zeros_like(p[:,0])
    np.savez(folder/'bindings.npz',**bindings)
    cfg['hair_variant']=str(dest.relative_to(CP))
    cfg['groom'].update(lashes_radius=1.,lashes_length=1.)
    cfg['native']=dict(lash_arc=trial)


def proposal(parent,folder,cfg,view):
    """Fit the direction, tip convergence and taper of four lash rows under fixed roots and preserved arc lengths. Check physical eye contact, unused lid columns and a second random seed."""
    lab=folder/'fit'/parent.name
    result=study(parent,lab,view)
    if not result['verified']:
        raise Indeterminate('The lash fit did not improve independent lid profiles')
    choice=result['trial']
    store_trial(folder,cfg,choice)
    return dict(curves=choice['audit'],trial=choice['index'],max_tip_displacement_mm=choice['peak_mm'],
               proof=digest(lab/'solution.json'),note='Individual lashes are inferred. Only the integrated eyelid profile is measured.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .feedback import load_rgb
    from .transport import LUMA
    ctx=context(selected()[0])
    a,b=[evaluate(ctx,load_rgb(p/'matched.png')[ctx['crop']]@LUMA) for p in (parent,folder)]
    physical=read(folder/'prepared.json')['statistics']
    recorded=read(folder/'params.json')['native']['lash_arc']
    if physical['collision'] or physical['sha']!=recorded['sha'] or physical['root_error_mm']>.00020:
        raise ValueError('Unverified distal lash movement')
    detail=consistency(parent,folder,before,after,['eyes','glasses','skin','head'])
    g=OPT['gates']
    ok=(improvement(a,dict(b,ok=True)) and detail['dino'][1]<detail['dino'][0]*g['dino']
        and detail['regional'][1,0]<detail['regional'][0,0]*g['regional']
        and detail['aligned'][1]>detail['aligned'][0]-g['alignment']
        and detail['delta_e'][1,0]<detail['delta_e'][0,0]+g['colour'])
    return bool(ok),dict(original=a,candidate=b,observed=physical,**detail)


def main():
    from .native_pass import perform
    return perform('inclination','lash_arc','p184_arc',proposal,criterion,
                   'front face eye bare_eye left45 right45',Indeterminate)


if __name__=='__main__':
    main()
