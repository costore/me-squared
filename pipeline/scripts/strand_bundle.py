"""Estimate small 3D tip displacements from integrated strand opacity at the observed camera."""
import numpy as np
from numba import njit
from .common import CP,ROOT,read,write,digest
from .regions import smooth
from . import shaft_flow as flow,tufts

WORK=CP/'feedback'
OPT=read(ROOT/'configs/strand-bundle.json')


class Inconclusive(ValueError):
    pass


def quadrature(points,diameter,opt=OPT):
    """Midpoint quadrature along each projected guide. Knot weights never move the root."""
    if (points.shape[:2]!=diameter.shape or points.ndim!=3 or points.shape[-1]!=2 or
            np.min(diameter)<=0 or not np.isfinite(points).all() or not np.isfinite(diameter).all()):
        raise ValueError('Invalid hair stroke')
    step=np.diff(points,axis=1)
    length=np.linalg.norm(step,axis=-1)
    count=np.maximum(1,np.ceil(length/opt['quadrature_px']).astype(int))
    k=len(points[0])-1
    source=np.repeat(np.arange(count.size),count.ravel())
    start=np.cumsum(count.ravel())-count.ravel()
    f=(np.arange(len(source))+.5-start[source])/count.ravel()[source]
    ids,idx=source//k,source%k
    p=points[ids,idx]+step[ids,idx]*f[:,None]
    d=diameter[ids,idx]*(1.-f)+diameter[ids,idx+1]*f
    # Hold the line density in each quadrature sample fixed. Conserve projected
    # mass under small tip motions, then check new foreshortening in Cycles.
    mass=length[ids,idx]*d/count[ids,idx]
    t=(idx+f)/k
    return ids.astype('i'),np.ascontiguousarray(np.c_[p,mass,t],dtype='d')


@njit(cache=True,inline='always')
def _basis(x):
    t=abs(x)
    if t<1.:
        return 2./3.-t*t+.5*t**3,(-2.+1.5*t)*x
    v=max(0.,2.-t)
    return v**3/6.,.5*v*v*(1. if x<0. else -1.)


@njit(cache=True)
def _splat(ids,site,motion,buffer,adjoint):
    h,w=buffer.shape
    result=np.zeros_like(motion)
    for i in range(len(ids)):
        j=ids[i]
        mass,t=site[i,2],site[i,3]
        x,y=site[i,0]+t*motion[j,0],site[i,1]+t*motion[j,1]
        l,b=int(np.floor(x)),int(np.floor(y))
        for v in range(max(0,b-1),min(h,b+3)):
            ky,dy=_basis(y-v)
            for u in range(max(0,l-1),min(w,l+3)):
                kx,dx=_basis(x-u)
                if adjoint:
                    value=buffer[v,u]*mass*t
                    result[j,0]+=ky*dx*value
                    result[j,1]+=kx*dy*value
                else:
                    buffer[v,u]+=mass*kx*ky
    return result


def extinction(geometry,motion,shape):
    image=np.zeros(shape,dtype='d')
    _splat(*geometry,motion,image,False)
    return image


def derivative(geometry,motion,adjoint):
    return _splat(*geometry,motion,adjoint,True)


def sensitivity(tau,plates,levels,px,opt=OPT):
    """Regress local extinction strength from matched width perturbations."""
    import cv2 as cv
    if len(plates)!=len(levels) or plates.shape[1:]!=tau.shape or np.any(tau<0.):
        raise ValueError('Expected the same film under each coverage level')
    a=np.exp(-np.asarray(levels)[:,None,None]*tau)
    x=a-a.mean(axis=0)
    y=plates-plates.mean(axis=0)
    den=(x*x).sum(axis=0)
    num=(x*y).sum(axis=0)
    low=lambda v:cv.GaussianBlur(v,(0,0),opt['sigma']*px)
    mass=low(den)
    strength=low(num)/(mass+opt['regularization'])
    return np.clip(strength,0.,1.)*smooth(mass/.061)


def scene_data(src,view,opt=OPT):
    from .camera import Camera
    from .coverage import read_hair
    cfg=read(src/'params.json')
    if not all(cfg['camera'].get(k)==v for k,v in [('zoom',1.),('shift_x',0.),('shift_y',0.)]):
        raise Inconclusive('Reference projection includes a separate sensor correction')
    ctx=tufts.domain(view)
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    p,r=read_hair(src,'scalp')
    return ctx,cam,p,r


def sites(src,view,ctx,cam,p,opt=OPT):
    from .anchor import Contact
    from .raster import sample
    xy=cam.project(p).mean(1)-np.array(ctx['box'][:2])-.5
    h,w=ctx['weight'].shape
    inside=(xy[:,0]>1.)&(xy[:,0]<w-2)&(xy[:,1]>1.)&(xy[:,1]<h-2)
    ids=np.flatnonzero(inside)
    w=sample(ctx['weight'],xy[ids])
    good=w>.003
    ids,w=ids[good],w[good]
    high=CP/read(src/'params.json')['material']['bake_dir']
    surface=Contact.surface(high)
    roots=p[ids,0]
    n=surface.distance(roots)[1]
    cosine=np.sum(tufts.normalized(cam.origin-roots)*n,axis=1)
    valid=cosine>-.056
    ids=ids[valid]
    a=w[valid]*smooth((cosine[valid]-.017)/.34)
    if len(ids)<opt['min_sites']:
        raise Inconclusive('No usable scalp flow')
    return ids,a


def package(path,n,ids,p,r,modes):
    if len(modes)!=len(p) or p.shape[:-1]!=r.shape or len(ids)!=r.shape[1]:
        raise ValueError('Unmatched sets of hair samples')
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,ids=ids,points=np.asarray(p,'f'),radii=np.asarray(r,'f'))
    return dict(file=path.relative_to(CP).as_posix(),digest=digest(path),options=dict(options=modes),initial=n)


def capture(src,lab,view,opt=OPT):
    from .optical_series import series
    ctx,cam,p,r=scene_data(src,view,opt)
    status=lab/'measurement.json'
    if not status.exists():
        ids,active=sites(src,view,ctx,cam,p,opt)
        levels=opt['probe']
        bank=package(lab/'width.npz',len(p),ids,np.stack([p[ids]]*len(levels)),np.stack([r[ids]*s for s in levels]),levels)
        np.save(lab/'weight.npy',active)
        write(status,dict(scene=digest(src/'portrait.blend'),probes=bank,mask=digest(lab/'weight.npy'),
                         radii=levels,version=src.name,sites=len(ids)))
    meta=read(status)
    if (meta['scene']!=digest(src/'portrait.blend') or meta['mask']!=digest(lab/'weight.npy') or
            meta['radii']!=opt['probe'] or meta['probes']['digest']!=digest(lab/'width.npz')):
        raise ValueError('Changed fibre photometry')
    out=series(src,lab/'exposures',view,'shaft_flow',meta['probes'],list(range(len(opt['probe']))),
               ctx['box'],opt['seed'],opt['samples'])
    print('Measured',meta['sites'],'shafts in',out,flush=True)
    return out


def cast(cam,p,tip):
    xy=cam.project(p)
    t=np.linspace(0.,1.,p.shape[1])
    q=cam.unproject(xy+t[None,:,None]*tip[:,None,:],cam.depth(p))
    q[:,0]=p[:,0]
    return q


def residual(delta,w,px,opt=OPT):
    """Robust two-scale loss with the adjoint of a masked, normalized Gaussian."""
    import cv2 as cv
    cfg=opt['fit']
    def smooth_image(v):
        return cv.GaussianBlur(v.astype('d'),(0,0),px*1.42,borderType=cv.BORDER_CONSTANT)
    weighted=np.where(w>0.,delta,0.)
    norm=np.maximum(.0001,smooth_image(w))
    hi=weighted-smooth_image(w*weighted)/norm
    def robust(v):
        r=cfg['scale']
        den=np.sqrt(1.+(v/r)**2)
        return r*r*np.sum(w*(den-1.)),w*v/den
    a,da=robust(weighted)
    b,db=robust(hi)
    return (a*cfg['fidelity']+b*cfg['slope'],
            cfg['fidelity']*da+cfg['slope']*(db-w*smooth_image(db/norm)))


def objective(model,offset,opt=OPT):
    tau=extinction(model['coded'],offset,model['base'].shape)
    light=np.exp(-tau)
    delta=model['base']-model['photo']+model['amplitude']*(light-np.exp(-model['tau']))
    loss,grad=residual(delta,model['mask'],model['px'],opt)
    adj=-grad*model['amplitude']*light
    jac=derivative(model['coded'],offset,adj)
    ridge=opt['fit']['restore']
    return loss+.5*ridge*np.sum(offset*offset),jac+ridge*offset


def solve(ctx,model,points,cam,active,opt=OPT):
    from scipy.optimize import minimize
    depth=cam.depth(points[:,-1])
    length=np.linalg.norm(points[:,-1]-points[:,0],axis=1)
    max_mm=np.minimum(length*opt['fraction'],opt['limit_mm'])*active
    extent=max_mm*cam.f/depth
    screen=cam.project(points[:,[0,-1]])
    along=tufts.normalized(screen[:,1]-screen[:,0])
    across=np.c_[-along[:,1],along[:,0]]
    coeff=np.stack([across,along*.48],1)*extent[:,None,None]
    def lift(u):
        return np.einsum('ij,ijk->ik',u.reshape(-1,2),coeff)
    losses=[]
    def loss(u):
        value,d=objective(model,lift(u),opt)
        losses.append(float(value))
        return value,np.einsum('ik,ijk->ij',d,coeff).ravel()
    result=minimize(loss,np.zeros(2*len(active)),method='L-BFGS-B',jac=True,bounds=[(-1.,1.)]*(2*len(active)),
                    options=dict(maxiter=opt['iterations'],ftol=1.e-8,maxcor=7))
    d=lift(result.x)
    move=np.linalg.norm(d,axis=1)*depth/cam.f
    ok=move>opt['min_mm']
    d[~ok]=0.
    return d,dict(start=losses[0],last=losses[-1],values=losses,steps=result.nit,stop=str(result.message),
                  n=int(ok.sum()),offset_mm=np.percentile(move,[10,50,90,100]))


def fields(ctx,opt=OPT):
    x,y,r,b=ctx['box']
    u,v=np.meshgrid(np.arange(x,r),np.arange(y,b))
    tile=max(2,round(ctx['px']*opt['hold_cell']))
    sel=(u//tile+3*(v//tile))%5==1
    return ctx['weight']*(~sel),ctx['weight']*sel


def objective_summary(ctx,image,opt=OPT):
    from .transport import LUMA
    a,b=fields(ctx,opt)
    delta=(image-ctx['photo'])@LUMA
    vals=tufts.score(ctx,image)
    return dict(fit=residual(delta,a,ctx['px'],opt)[0]/a.sum(),held=residual(delta,b,ctx['px'],opt)[0]/b.sum(),
                overall=vals['held'],spectrum=vals['spectrum'],tone=vals['tone'],direction=vals['direction'])


def qualifies(a,b,opt=OPT):
    return all(b[k]<a[k]*opt['gate'][k] for k in ['fit','held','overall','spectrum','tone','direction'])


def estimate(src,lab,view,opt=OPT):
    from .transport import LUMA
    from .feedback import load_rgb
    from .anchor import Contact,stats
    plates=capture(src,lab,view,opt)
    ctx,cam,p,r=scene_data(src,view,opt)
    with np.load(lab/'width.npz') as pack:
        ids=pack['ids']
    active=np.load(lab/'weight.npy')
    selected=p[ids]
    xy=cam.project(selected)-np.array(ctx['box'][:2])-.5
    diameter=2.*r[ids]*cam.f/cam.depth(selected)
    observations=np.asarray([load_rgb(plates/f'{i:03d}.png')[ctx['area']]@LUMA for i in range(len(opt['probe']))])
    geom=quadrature(xy,diameter,opt)
    tau=extinction(geom,np.zeros((len(ids),2)),ctx['weight'].shape)
    sensitivity_map=sensitivity(tau,observations[:-1],opt['probe'][:-1],ctx['px'],opt)
    raw=observations[-1]-observations[0]
    estimated=sensitivity_map*(np.exp(-tau*opt['probe'][-1])-np.exp(-tau))
    err=raw-estimated
    holdout=fields(ctx,opt)
    confidence=smooth((sensitivity_map-.026)/opt['min_slope'])
    from .gloss import mean
    confidence*=smooth((.115-mean(abs(err),ctx['weight'],2.42*ctx['px']))/.08)
    w=ctx['weight']*confidence
    avg=lambda z:float(np.average(z,weights=w))
    calibration=dict(mae=avg(abs(err)),initial_mae=avg(abs(raw)),coverage=float(w.sum()/ctx['weight'].sum()),
            estimate=avg(abs(estimated)),std=float(np.std(sensitivity_map)),geometry=tufts.registration(src))
    write(lab/'diagnosis.json',calibration)
    print('Slope check',calibration['mae'],calibration['initial_mae'],calibration['coverage'],flush=True)
    if (calibration['mae']>=min(opt['fit']['loss_limit'],calibration['initial_mae']) or calibration['coverage']<.22):
        raise Inconclusive('The zero-order optical model is too weak for the integrated lines')
    mask=holdout[0]*confidence
    model=dict(coded=geom,tau=tau,amplitude=sensitivity_map,mask=mask,
               photo=ctx['photo']@LUMA,base=observations[0],px=ctx['px'])
    motion,rec=solve(ctx,model,selected,cam,active,opt)
    print('Tip motion',rec['start'],rec['last'],rec['n'],rec['offset_mm'],flush=True)
    if rec['n']<opt['min_sites'] or rec['last']>=rec['start']:
        raise Inconclusive('No reliable displacement of the shafts')
    contact=Contact.surface(CP/read(src/'params.json')['material']['bake_dir'])
    samples=[0.]+opt['probes']
    positions=[]
    proofs=[]
    for scale in samples:
        q=cast(cam,selected,motion*scale).astype('f') if scale else selected.copy()
        d=contact.distance(q[:,[0,-1]])[0]
        # Root coordinates are identical by construction. Do not move a hidden tip
        # out of the surface unless the corresponding source tip was visible.
        if scale:
            diff=np.linalg.norm(q[:,-1]-selected[:,-1],axis=1)
            bad=(d[:,1]<.014)|(diff>opt['limit_mm']*opt['extent'])
            q[bad]=selected[bad]
            d[bad]=contact.distance(q[bad][:,[0,-1]])[0] if bad.any() else d[bad]
        displacement=np.linalg.norm(q[:,-1]-selected[:,-1],axis=1)
        proof=stats(d)
        proof.update(max_mm=float(displacement.max()),active=int((displacement>.003).sum()),
                     moved_roots=int(np.any(q[:,0]!=selected[:,0],axis=1).sum()))
        if proof['unattached'] or proof['submerged_tips'] or proof['moved_roots']:
            raise Inconclusive('Invalid hair/scalp contact')
        positions.append(q)
        proofs.append(proof)
    plan=package(lab/'shift.npz',len(p),ids,np.stack(positions),np.stack([r[ids]]*len(positions)),samples)
    report=dict(control=plan,adjustment=rec,contacts=proofs,source=src.name,settings=opt,calibration=calibration)
    write(lab/'fit.json',report)
    return report


def expose(src,lab,view,plan,tests,samples,seed,opt=OPT):
    from .optical_series import series
    from .feedback import load_rgb
    ctx=tufts.domain(view)
    path=series(src,lab,view,'shaft_flow',plan,tests,ctx['box'],seed,samples)
    rows=[]
    for i,j in enumerate(tests):
        result=objective_summary(ctx,load_rgb(path/f'{i:03d}.png')[ctx['area']],opt)
        print('Tip control',j,np.round(list(result.values()),7),flush=True)
        rows.append(dict(result,version=j))
    write(lab/'quality.json',dict(rows=rows,path=path.relative_to(CP).as_posix(),sha=digest(path/'series.json')))
    return rows


def study(src,lab,view,opt=OPT):
    file=lab/'fit.json'
    info=read(file) if file.exists() else estimate(src,lab,view,opt)
    if (info['source']!=src.name or info['settings']!=opt or info['calibration']['geometry']!=tufts.registration(src) or
        info['control']['digest']!=digest(lab/'shift.npz') or
        read(lab/'measurement.json')['scene']!=digest(src/'portrait.blend')):
        raise ValueError('Mismatched tuft motion')
    steps=list(range(1+len(opt['probes'])))
    metrics=expose(src,lab/'preview',view,info['control'],steps,opt['pilot_samples'],opt['seed']+746,opt)
    winner=min(metrics[1:],key=lambda a:a['fit'])
    check=expose(src,lab/'confirm',view,info['control'],[0,winner['version']],opt['independent_samples'],opt['seed']+381,opt)
    ok=qualifies(metrics[0],winner,opt) and qualifies(*check,opt)
    report=dict(version=src.name,settings=opt,parameters=digest(file),scores=metrics,
                selected=winner['version'],verification=check,qualified=ok)
    write(lab/'choice.json',report)
    return report


def proposal(src,folder,cfg,view):
    """Keep every root fixed. Calibrate transmission with a width sweep on the actual groom, estimate subpixel tip motion from a differentiable line integral, then check held samples and all rooted curves on an independently sampled exposure."""
    from .lash_fit import revise
    base=folder/'field'/src.name
    selection=study(src,base,view)
    if not selection['qualified']:
        raise Inconclusive('Proposed line motion did not preserve held detail and overall frequency on two renders')
    info=read(base/'fit.json')
    mode=selection['selected']
    def update(key,p,r):
        if key!='scalp':
            return p,r,None
        with np.load(base/'shift.npz') as data:
            q,t=flow.variant(p,r,data,mode)
        if not np.array_equal(q[:,0],p[:,0]) or not np.array_equal(t,r):
            raise ValueError('Unexpected changes to root position or calibre')
        return q,t,info['contacts'][mode]
    record=revise(src,folder,cfg,update)
    cfg['native']=dict(shaft_flow=dict(source=info['control'],mode=mode,expected=cfg['hair_variant']))
    cfg['quality']=read(src/'params.json')['quality']
    return dict(metrics=selection,contact=record['diagnostics'],adjustment=info['adjustment'],calibration=info['calibration'],
                limit='Time of capture growth direction inferred with uncertain strand correspondence.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .complexion import consistency
    view=selected()[0]
    target=tufts.domain(view)
    a,b=[objective_summary(target,load_rgb(q/'matched.png')[target['area']]) for q in (parent,folder)]
    details=consistency(parent,folder,before,after,['hair','forehead','head'])
    g=OPT['gate']
    ok=(qualifies(a,b) and details['dino'][1]<g['dino']*details['dino'][0] and
            details['regional'][1,0]<details['regional'][0,0]*g['local'] and
            details['aligned'][1]>details['aligned'][0]-g['identity'] and
            after['regions']['skin']['delta_e76']<before['regions']['skin']['delta_e76']+g['de'])
    return bool(ok),dict(previous=a,updated=b,measured=read(folder/'hairstyle.json'),**details)


def main():
    from .analyze_photos import selected
    from .revision import search
    parent=WORK/read(WORK/'tufts.json')['best']
    fit='hairline' in selected()[0]['ann'] and 'scalp' in read(parent/'params.json').get('optical_scene',{}).get('filament',{})
    search('tufts','strand_bundle','p178_bundle',proposal,criterion,'front face left45 right45 left90 right90',
           '' if fit else 'No hairline with measured optical support',errors=(Inconclusive,tufts.Insufficient))


if __name__=='__main__':
    main()
