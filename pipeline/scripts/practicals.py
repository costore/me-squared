"""Recover compact room luminaires from signed rim shadows and global colour."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
import cv2 as cv
from .common import CP,ROOT,read,write,digest
from .runtime import blender
from .penumbra import sample_layout
from .regions import curve,linear,srgb,blur,smooth,masks,inflate
from .transport import fit,LUMA,average
from .raster import sample

OPT=read(ROOT/'configs/practicals.json')


def design(original,basis,opt):
    lamps,prior=sample_layout(original,opt)
    # Several baselines describe the real perspective parallax of the
    # frame against the nose, viewed through the registered selfie camera.
    for row in basis:
        for d in opt['widths_m']:
            lamps.append(dict(position=row['position'],target=row['target'],diameter=d,
                energy=opt['energy'],path='%02d.exr'%len(lamps)))
    prior=np.pad(prior,[(0,len(lamps)-len(prior)),(0,0)])
    return lamps,prior


def sweep(parent,folder,view,opt=OPT):
    from .cast_light import estimate
    dest=folder/'lights'
    dest.mkdir(exist_ok=True,parents=True)
    table=dest/'layout.json'
    source=digest(parent/'portrait.blend')
    angular=dest/'prediction.json'
    if not angular.is_file():
        data=estimate(parent,view) if 'cast_shadow_bands' in view['ann'] else []
        write(angular,dict(source=source,pose=data))
    if read(angular)['source']!=source:
        raise ValueError('Lamp trace belongs to another scene')
    rays=read(angular)['pose']
    lamps,prior=design(read(parent/'params.json')['light']['calibrated'],rays,opt)
    spec=dict(lights=lamps,prior=prior.tolist(),parent=parent.name,parent_sha=source,cfg=opt)
    if table.exists():
        prev=read(table)
        if prev['lights']!=lamps or prev['parent_sha']!=source or any(
           prev['cfg'][k]!=opt[k] for k in ['resolution_pct','denoise_probes','probe_samples']):
            raise ValueError('Lighting measurement requires a new folder')
    else:
        write(table,spec)
    files=[dest/'fixed.exr']+[dest/lamp['path'] for lamp in lamps]
    if (not (dest/'complete.json').exists() or not all(p.is_file() for p in files)):
        blender('room-sweep','probe_penumbra',dest,file=parent/'portrait.blend',log=folder/'lights.log')
    meta=read(dest/'complete.json')
    if meta['layout_sha']!=digest(table) or meta['count']!=len(lamps)+1:
        raise ValueError('Incomplete room transport measurement')
    return dest,lamps,prior


def sections(trace,scale):
    """Sample gradients perpendicular to the marked frame projection."""
    u=np.linspace(-1.,1.,35,dtype='f')
    pos=[]; weight=[]; radii=[]
    for item in trace:
        arc=np.asarray(item['polyline'])
        n=max(14,round(np.linalg.norm(np.diff(arc,axis=0),axis=1).sum()*.41))
        center=curve(arc,n+4,False)[2:-2]
        v=np.gradient(center,axis=0)
        axis=v[:,::-1]*[-1.,1.]/np.maximum(1.e-7,np.linalg.norm(v,axis=1,keepdims=True))
        width=item['width']*.87+2.75
        coords=(center[:,None,:]+width*axis[:,None,:]*u[None,:,None])
        pos.append((coords+.5)*scale-.5)
        weight.append(np.broadcast_to((1.-.54*abs(u))*item['strength'],(n,len(u))))
        radii.append(np.full(n,width))
    return (np.vstack(pos).astype('f'),np.vstack(weight).astype('f'),u,np.concatenate(radii))


def scan(data,xy):
    return sample(data,xy)


def darkness(profile,u):
    """Depth of the shade compared with adjacent unoccluded tissue."""
    rim=profile[:,abs(u)>.69].mean(1)
    core=profile[:,abs(u)<.23].mean(1)
    return rim-core


def robust(x,y,weight,prior,damping,cut):
    return fit(x,y,weight,prior,damping,cut)


def indices(mask,priority,detail,budget,block):
    y,x=np.mgrid[:mask.shape[0],:mask.shape[1]]
    test=((x//block+2*(y//block))%7==1)
    available=(mask>.044)&~test
    if available.sum()<200 or (mask*test).sum()<12.:
        raise ValueError('Too little reliable skin for independent light calibration')
    rng=np.random.default_rng(OPT['seed'])
    flat=np.flatnonzero(available)
    density=(.63+.33*priority+.15*detail).ravel()[flat].astype('d')
    chosen=rng.choice(flat,min(budget,len(flat)),replace=False,p=density/density.sum())
    return chosen,test


def to_linear(image,gamma,exposure):
    return linear(np.clip(image,0.,1.)**gamma)*2.**(-exposure)


def to_display(radiance,gamma,exposure):
    return np.clip(srgb(radiance*2.**exposure),0.,1.)**(1./gamma)


def features(im,ids,points,u,scales):
    """Linear operators mapping a Cycles pass to tone, contrast and signed shadow depth."""
    x,y,z=[blur(im,r) for r in scales]
    def gather(field):
        return field.reshape(-1,3)[ids]
    p=scan(x,points)
    raw=p.reshape(-1,3)
    relative=(p-p.mean(1,keepdims=True)).reshape(-1,3)
    return gather(x),gather(x-y),gather(y-z),raw,relative,darkness(p,u)


def active_lamps(gains,layout):
    lights=[]
    for row,light in zip(gains,layout):
        strength=np.max(row)
        if strength>1.e-5:
            lights.append({**light,'energy':strength*light['energy'],'color':row/strength})
    return lights


def targets(view,size):
    from .evaluate import sample_regions
    from .reflectance import protected
    parts=sample_regions(view)
    mask=masks(view)
    def resized(im):
        return cv.resize(im.astype('f'),size,interpolation=cv.INTER_AREA)
    broad=(.92*parts['skin']+.49*parts['nose']+.43*parts['forehead']+
           .87*parts['periocular']+.94*parts['lips']+.93*parts['beard']+
           .41*parts['brows']+.23*parts['hair']+.38*parts['eyes']+.21*parts['glasses'])
    trace=protected(view)
    excluded=np.maximum.reduce([mask[k] for k in ['nostrils','eyes','frame','brow']])
    bound=(1.-blur(inflate(excluded,3.),1.35))
    important=trace*bound
    detail=bound*(.38*broad+1.18*parts['periocular']+.49*parts['nose']+.67*parts['lips']+1.56*important)
    return tuple(resized(a) for a in (broad,important,detail,bound))


def gather_data(folder,lamps,view,opt):
    def load(file):
        value=cv.imread(str(folder/file),-1)
        if value is None or value.ndim!=3 or not np.isfinite(value).all():
            raise ValueError('Corrupt light pass '+file)
        return np.ascontiguousarray(np.maximum(0.,value[:,:,:3][:,:,::-1]),'f')
    fixed=load('fixed.exr')
    h,w=fixed.shape[:2]
    target=cv.resize(view['rgb'].astype('f')/255.,(w,h),interpolation=cv.INTER_AREA)
    weight,focus,detail,clean=targets(view,(w,h))
    ids,held=indices(weight,focus,detail,opt['budget'],opt['test_block'])
    xx,ww,u,radii=sections(view['ann']['cast_shadow_bands'],w/view['rgb'].shape[1])
    ww=ww*scan(clean,xx)
    # Hold out entire cross sections in addition to image blocks.
    hold_profile=(np.arange(len(xx))//3)%5==1
    exclude=(scan(held.astype('f'),xx)>.005)|hold_profile[:,None]
    pf=ww*(1.-exclude)
    contrast=pf.mean(1)*(pf.min(1)>.025)
    weights=[(weight+2.46*focus).ravel()[ids],detail.ravel()[ids],detail.ravel()[ids],
              pf.ravel(),pf.ravel(),contrast]
    stack=np.empty((*fixed.shape,len(lamps)),'f')
    for i,row in enumerate(lamps):
        stack[:,:,:,i]=np.maximum(0.,load(row['path'])-fixed)
    return dict(stack=stack,fixed=fixed,target=target,weight=weight,focus=focus,detail=detail,
                held=held,hold_profile=hold_profile,ww=ww,xx=xx,u=u,radii=radii,ids=ids,
                weights=weights)


def objective(target,pred,weight,focus,detail,held,xx,ww,u,hold_profile,scales):
    residual=target-pred
    delta=residual@LUMA
    errors=np.minimum(.24,abs(residual)).mean(2)
    broad=average(errors,held*weight)
    region=average(errors,held*focus)
    bands=[blur(delta,k) for k in scales]
    mid=average(abs(bands[1]-bands[2]),held*detail)
    fine=average(abs(bands[0]-bands[1]),held*detail)
    line=scan(bands[0],xx)
    mask=ww*hold_profile[:,None]
    profile=average(abs(line-line.mean(1,keepdims=True)),mask)
    contrast=average(abs(darkness(line,u)),mask.mean(1))
    loss=(broad+.32*region+.49*mid+.27*fine+.38*profile+.21*contrast)
    return dict(broad=broad,region=region,mid=mid,fine=fine,profile=profile,
                signed_contrast_mae=contrast,loss=loss)


def record(cache,row):
    if cache is not None:
        write(cache/('%s_%s.json'%(row['gamma'],row['weight'])),row)


def resume(cache,gamma,weight,key):
    if cache is not None:
        path=cache/('%s_%s.json'%(gamma,weight))
        if path.is_file():
            row=read(path)
            if row['signature']==key:
                return row


def lighting(data,prior,cam,opt,cache=None,key=None):
    """Solve irradiance using non-negative RGB power, regularized to a shared spectrum."""
    ids,xx,u,ww=(data[key] for key in ['ids','xx','u','ww'])
    fixed,fields,target=(data[key] for key in ['fixed','stack','target'])
    method=['weight','focus','detail','held','xx','ww','u','hold_profile']
    def analyze(im):
        return features(im,ids,xx,u,opt['scales'])
    def score(power,gamma):
        indirect=fixed+np.einsum('hwci,ic->hwc',fields,power.astype('f'))
        estimate=to_display(indirect,gamma,cam['exposure'])
        return objective(target,estimate,*(data[key] for key in method),opt['scales'])
    previous=dict(**score(prior,cam['gamma']),gamma=cam['gamma'],gains=prior)
    source=analyze(fixed)
    basis=np.stack([np.vstack(analyze(fields[:,:,:,j])) for j in range(len(prior))],axis=2)
    B=np.einsum('nck,c->nk',basis,LUMA)
    tests=[]
    for gamma in opt['gamma']:
        desired=analyze(to_linear(target,gamma,cam['exposure']))
        dark=np.maximum(.008,desired[3]@LUMA)
        v=1./np.sqrt((desired[0]@LUMA)+.054)
        p=1./np.sqrt(dark+.063)
        mean=1./np.sqrt(dark.reshape(len(xx),-1).mean(1)+.05)
        gain=np.concatenate([v,1.36*v,1.52*v,p,1.85*p,1.94*mean])
        A=B*gain[:,None]
        rhs=np.vstack(desired)-np.vstack(source)
        Y=rhs*gain[:,None]
        for emphasis in opt['profiles']:
            row=resume(cache,gamma,emphasis,key)
            if row is not None:
                tests.append(row)
                continue
            strength=[1.,.74,.91,.62*emphasis,1.28*emphasis,.23*emphasis]
            weights=np.concatenate([val*factor*len(v)/max(.01,val.sum())
                                      for factor,val in zip(strength,data['weights'])])
            energy=robust(A,Y@LUMA,weights,prior@LUMA,opt['ridge'],.056)
            use=energy>max(.0006,.0025*energy.max())
            if not np.any(use):
                continue
            powers=np.zeros_like(prior)
            # Smooth colour shifts allowed, never monochromatic lamps.
            for j in range(3):
                mat=basis[:,j,:][:,use]*gain[:,None]
                values=robust(mat,Y[:,j],weights,energy[use],opt['chroma_ridge'],.058)
                fraction=opt['color_limit']
                powers[use,j]=np.clip(values,energy[use]*(1.-fraction),energy[use]*(1.+fraction))
            row=dict(**score(powers,gamma),gains=powers,gamma=gamma,weight=emphasis,n=int(use.sum()))
            row.update(signature=key)
            record(cache,row)
            tests.append(row)
            print('Probe fit %.3f scale %.2f error %.5f skin %.5f contrast %.5f'%(gamma,emphasis,
                 row['loss'],row['broad'],row['signed_contrast_mae']),flush=True)
    if not tests:
        raise ValueError('Transport estimate has no positive powers')
    candidates=[r for r in tests if r['broad']<=previous['broad']*1.097]
    best=min(candidates or tests,key=lambda p:p['loss'])
    return dict(before=previous,fit=best,tests=tests,training=len(ids),
                held_pixels=int(np.count_nonzero(data['held']&(data['weight']>.04))),
                held_profiles=int(data['hold_profile'].sum()),methods='Fixed view and HDRI, disjoint sample blocks and withheld sections of measured cast shadows.')


def fit_and_record(folder,lamps,prior,cfg,view,opt=OPT):
    cv.setNumThreads(5)
    cached=folder/'solution.json'
    if cached.exists():
        info=read(cached)
        if info['options']==opt and info['parent']==read(folder/'lights/layout.json')['parent_sha']:
            return info
    data=gather_data(folder/'lights',lamps,view,opt)
    from .journal import signature
    stamp=signature(read(folder/'lights/layout.json')['parent_sha'],[opt,cfg['camera']],
                       [ROOT/'scripts/practicals.py',folder/'lights/layout.json'])
    result=lighting(data,prior,cfg['camera'],opt,folder/'fits',stamp)
    result.update(options=opt,parent=read(folder/'lights/layout.json')['parent_sha'])
    write(cached,result)
    return result


def proposal(parent,folder,cfg,view):
    """Relight the portrait using measured Cycles transport. Recover compact ceiling sources from signed shadow cross sections under the rims, independent of the diffuse texture."""
    dest,lamps,prior=sweep(parent,folder,view)
    solution=fit_and_record(folder,lamps,prior,cfg,view)
    best=solution['fit']
    active=active_lamps(np.asarray(best['gains']),lamps)
    cfg['camera']['gamma']=best['gamma']
    cfg['light']['calibrated']=active
    cfg['quality']=OPT['samples']
    return dict(probes=len(lamps)+1,estimates=read(dest/'prediction.json')['pose'],
                held=[solution['before'],best],recovered=active)


def criterion(parent,folder,before,after):
    from .feedback import load_rgb
    from .analyze_photos import selected
    view=selected()[0]
    h,w=view['rgb'].shape[:2]
    broad,focus,detail,bound=targets(view,(w,h))
    xy,confidence,u,radius=sections(view['ann']['cast_shadow_bands'],1.)
    ww=confidence*scan(bound,xy)
    def evaluate(root):
        pred=load_rgb(root/'matched.png',(w,h))
        return objective(view['rgb'].astype('f')/255.,pred,broad,focus,detail,1.,xy,ww,u,
             np.ones(len(xy),bool),np.array(OPT['scales'])*100./OPT['resolution_pct'])
    a,b=map(evaluate,[parent,folder])
    scores=read(folder/'solution.json')
    improved=(b['loss']<a['loss'] or (b['signed_contrast_mae']<a['signed_contrast_mae']*.933 and
              b['broad']<=a['broad']*1.075))
    return improved,dict(baseline=a,rendered=b,held_loss=[scores[k]['loss'] for k in ['before','fit']])
