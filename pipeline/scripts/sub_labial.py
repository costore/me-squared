"""Estimate broad pigment at observed beard roots and keep visible hair as actual curves."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from .regions import smooth

OPT=read(ROOT/'configs/sub-labial.json')


def volume(p):
    x,y,z=p.T
    return (smooth((z-99.3)/5.9)*smooth((y+61.7)/4.4)*
            smooth((-37.5-y)/3.)*smooth((21.-abs(x))/4.8))


def nearby(p,roots,opt=OPT):
    from scipy.spatial import cKDTree
    if not len(roots) or not np.isfinite(roots).all():
        raise ValueError('Missing sublabial root support')
    distance=cKDTree(roots).query(p,workers=4)[0]
    radius=opt['max_root_mm']
    return volume(p)*smooth((radius-distance)/(radius-opt['full_root_mm']))


def mixture(xy,opt=OPT):
    """Nine broad zones only, independent of capture illumination and pixel colour."""
    x,y=xy.T
    w=smooth((y-7.)/21.)*smooth((145.-y)/43.)*smooth((99.-abs(x))/34.)
    parts=[]
    for cx,cy,s,t in opt['sites']:
        parts.append(-.5*(((x-cx)/s)**2+((y-cy)/t)**2))
    values=np.stack(parts,axis=1)
    basis=np.exp(values-values.max(1,keepdims=True))
    return w,basis/basis.sum(1,keepdims=True)


def tuft(xy):
    x,y=xy.T
    return smooth((y-9.)/18.)*smooth((108.-y)/41.)*smooth((81.-abs(x))/42.)


def tint(rgb,w,b,coef,opt=OPT):
    coef=np.asarray(coef)
    if (coef.shape!=(b.shape[1],2) or rgb.shape!=(len(w),3) or not np.isfinite(coef).all()
            or np.any(coef<0.) or np.any(coef>np.asarray(opt['maximum'])+1.e-7)
            or not ((w>=0.)&(w<=1.)).all()):
        raise ValueError('Invalid shaft pigmentation')
    loss=np.minimum(opt['upper_loss'],b@coef@np.asarray(opt['attenuation']))
    out=rgb.copy()
    out*=1.-loss*w[:,None]
    return out


def origin(view):
    pts=np.asarray(view['ann']['lip_lower'])
    return np.array([.5*(pts[0,0]+pts[-1,0]),pts[:,1].max()]),view['row']['face_width_px']/710.


def footprint(view,opt=OPT):
    mid,px=origin(view)
    h,w=view['rgb'].shape[:2]
    a,b=np.maximum(0,np.floor(mid-np.array([145,36])*px)).astype(int)
    c,d=np.minimum([w,h],np.ceil(mid+np.array([145,180])*px)).astype(int)
    y,x=np.mgrid[b:d,a:c]
    xy=(np.stack([x,y],-1)-mid)/px
    weight=mixture(xy.reshape(-1,2),opt)[0].reshape(y.shape).astype('f')
    sz=max(5,round(opt['tiles']*px))
    held=((x//sz)+2*(y//sz))%5==2
    return [int(t) for t in (a,b,c,d)],xy,weight,held


def texture(src,folder,sites,levels,opt=OPT,*,detail=None):
    import cv2 as cv
    folder.mkdir(exist_ok=True,parents=True)
    rgb=cv.imread(str(src),-1)
    if rgb.dtype!=np.uint16 or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError('Need lossless material samples')
    y,x=sites['y'],sites['x']
    c=rgb[y,x,::-1]/65535.
    changed=tint(c,sites['w'],sites['b'],levels,opt)
    if detail is not None:
        changed=detail(changed)
    rgb[y,x]=np.round(65535.*changed[:,::-1]).astype('u2')
    flat=rgb.reshape(-1,3)
    flat[sites['dst']]=flat[sites['src']]
    out=folder/'albedo.png'
    if not out.exists():
        tmp=folder/'albedo.tmp.png'
        if not cv.imwrite(str(tmp),rgb,[cv.IMWRITE_PNG_COMPRESSION,2]):
            raise IOError('Tint write failed')
        tmp.replace(out)
    if not np.array_equal(rgb,cv.imread(str(out),-1)):
        raise ValueError('Different sublabial material stored here')
    return dict(source=digest(src),sha=digest(out),texels=len(y),gutter=len(sites['src']),
              maximum=(c-changed).max(0).tolist(),mean=(c-changed).mean(0).tolist())


def atlas(src,view,ctx,opt=OPT):
    from .surface_atlas import chart,spread
    mid,px=origin(view)
    high=CP/read(src/'params.json')['material']['bake_dir']
    valid=np.load(CP/'05_skin/valid.npy')
    with np.load(high/'registered.npz') as data:
        p=np.load(high/'portrait_sculpt.npy')
        y,x,xyz=chart(p,data['q'],data['uv'],volume(p),len(valid))
    w=nearby(xyz,ctx['roots'],opt)
    support,basis=mixture((ctx['cam'].project(xyz)-.5-mid)/px,opt)
    w*=support
    ids=w>.0001
    y,x=y[ids],x[ids]
    if len(y)<2000 or len(y)>.03*valid.size:
        raise ValueError('Uncertain sublabial UV support')
    mask=np.zeros_like(valid)
    mask[y,x]=True
    dst,source=spread(valid|mask,mask,24)
    return dict(x=x,y=y,dst=dst,src=source,b=basis[ids],w=w[ids])


def tip_profile(p,r,n,xy,amount,spec):
    """Keep shaft bases intact. Reduce only the distal projection within a sparse zone."""
    from .goatee import fair
    t=np.linspace(0.,1.,p.shape[1])
    x,y=xy.transpose(2,0,1)
    mask=smooth((y-spec['begin'])/spec['rise'])*smooth((114.-y)/34.)
    mask*=smooth((73.-abs(x))/35.)
    mask*=smooth((p[:,0,2,None]-99.)/6.)
    distal=smooth((t-.2)/.67)
    mass=amount*mask*distal[None]
    active=np.any(mass>1.e-6,axis=1)
    normal=n[:,None,:]
    v=p-p[:,:1]
    offset=fair(p)-p
    delta=offset*spec['fair']-spec['span']*v*distal[None,:,None]
    planar=delta-(delta*normal).sum(-1,keepdims=True)*normal
    result=(p+mass[...,None]*planar).astype(p.dtype)
    widths=(r*(1.-spec['diameter']*mass)).astype(r.dtype)
    result[~active]=p[~active]
    widths[~active]=r[~active]
    return result,widths,active


def curve(ctx,view,weight,opt=OPT):
    from .beard_cut import modify
    from .goatee import guard
    if not 0.<=weight<=1.:
        raise ValueError('Width adjustment outside supported range')
    p,r,c=[ctx[k] for k in ('p','r','c')]
    if weight==0.:
        return p,r,c,dict(moved=0,reverted=0)
    mid,px=origin(view)
    q=ctx['cam'].project(p)-.5
    if 'ends' in opt:
        n=ctx['surface'].distance(p[:,0])[1]
        x,y,ids=tip_profile(p,r,n,(q-mid)/px,weight,opt['ends'])
        if not ids.any():
            raise ValueError('No real tips in the sparse support')
        x[ids],proof=guard(p[ids],x[ids],ctx['surface'])
        proof.update(active=int(ids.sum()),mean_radius=float(y[ids,-4].mean()))
        return x,y,c,proof
    mass=tuft(((q-mid)/px).reshape(-1,2)).reshape(p.shape[:2])
    select=smooth((p[:,0,2]-99.)/6.)
    scale=weight*select*np.average(mass,1,weights=np.linspace(.65,1.,p.shape[1]))
    x,y,z=modify(p,r,c,scale,np.zeros_like(c),opt['tuft'])
    where=scale>1.e-7
    x[where],proof=guard(p[where],x[where],ctx['surface'])
    if not np.array_equal(p[:,0],x[:,0]) or not np.array_equal(r[~where],y[~where]):
        raise ValueError('Altered follicle positions or unrelated shafts')
    proof.update(active=int(where.sum()),mean_radius=float(y[where,0].mean()))
    return x,y,z,proof


def setup(src,view):
    from .facial_fibres import geometry
    ctx=geometry(src,view,'beard')
    return ctx,atlas(src,view,ctx)


def steps(src,lab,view,context,variants,opt=OPT):
    from .facial_fibres import store
    ctx,sites=context
    rows=[]
    for i,(levels,amount) in enumerate(variants):
        levels=np.asarray(levels)
        p,r,c,safety=curve(ctx,view,amount,opt)
        control=store(lab/'curves',i,'beard',p,r,c,ctx['roots'],dict(controls=[amount],contact=safety))
        if not np.any(levels):
            folder=src
            record=dict(sha=digest(src/'albedo.png'))
        else:
            folder=lab/('level-%02d'%i)
            record=texture(src/'albedo.png',folder,sites,levels,opt)
        rows.append(dict(params=[i,levels.tolist(),float(amount)],groom=control,
                      folder=folder.relative_to(CP).as_posix(),channels=dict(albedo=record)))
    return rows


def capture(src,lab,view,rows,stage,opt=OPT,cpu=False):
    from .waterline import border
    from .pigment_delta import resized
    from .optical_series import check
    from .runtime import blender
    from .production_batches import on
    setting=opt[stage]
    original=list(view['rgb'].shape[1::-1])
    edge=setting.get('edge',original[1])
    target=[round(edge*original[0]/original[1]),edge]
    area=footprint(view,opt)[0]
    scaled=resized(area,original,target)
    parent=src/'portrait.blend'
    spec=dict(trials=rows,model=digest(parent),resolution=target,original=original,
              rect=area,box=scaled,border=border(scaled,target),samples=setting['samples'],
              seed=setting['seed'],method=digest(ROOT/'scripts/probe_sub_labial.py'))
    plan=lab/'plan.json'
    if not plan.exists():
        write(plan,spec)
    if read(plan)!=spec:
        raise ValueError('Another protocol is already registered')
    if not (lab/'series.json').exists():
        blender('Sub-lip '+stage,'probe_sub_labial','controls',lab,file=parent,log=lab/'cycles.log')
    series=read(lab/'series.json')
    if not check(lab,series):
        if cpu:
            raise ValueError('Different devices within one optical comparison')
        with on('CPU'):
            return capture(src,lab/'cpu',view,rows,stage,opt,True)
    for item,trial in zip(series,rows,strict=True):
        d=item['geometry']
        if (d['settings']!=trial['params'] or d['hair']['sha']!=trial['groom']['sha']
            or d['pigment']!=trial['channels']['albedo']['sha']):
            raise ValueError('Unexpected joint pigment/shaft condition')
    return lab


def calibrate(src,lab,view,context,opt=OPT):
    recipes=[(np.tile([x,y],(len(opt['sites']),1)),t) for x,y,t in opt['probes']]
    controls=steps(src,lab/'responses',view,context,recipes,opt)
    return capture(src,lab/'measurement',view,controls,'measurement',opt)


def fit(goal,plates,w,xy,amount,px,opt=OPT):
    """Bounded joint fit on signed Cycles changes. The nine zones share a smoothness prior."""
    from .goatee import lowpass
    from scipy.optimize import minimize
    levels=np.asarray(opt['probes'])
    if (len(plates)!=len(levels) or not 0<=amount<=1 or not np.allclose(levels[0],0.)
           or goal.shape!=plates.shape[1:] or w.sum()<350. or np.any(w<0.)
           or np.linalg.matrix_rank(levels)<3):
        raise ValueError('Unpaired pigment calibration')
    f=opt['fit']
    use=w>.00001
    mix=mixture(xy[use],opt)[1]
    n=len(opt['sites'])
    def low(t):
        return np.stack([lowpass(v.astype('d'),w.astype('d'),f['sigma']*px)[use] for v in t.transpose(2,0,1)],-1)
    controls=np.stack([low(u-plates[0]) for u in plates])
    target=low(goal-plates[0])
    jac=np.einsum('ka,abc->bck',np.linalg.pinv(levels),controls)
    y=(target-amount*jac[...,2]).ravel()
    design=(mix[:,None,:,None]*jac[:,:,None,:2]).reshape(-1,2*n)
    weights=(w[use,None]*np.array([.275,.455,.27])).ravel()
    weights/=weights.sum()
    if not np.isfinite(design).all() or np.max(abs(design))<.001:
        raise ValueError('Insufficient skin colour response')
    centers=np.asarray(opt['sites'])[:,:2]
    distance=np.linalg.norm(centers[:,None]-centers[None,:],axis=-1)
    near=np.exp(-.5*(distance/35.)**2)
    laplace=np.diag(near.sum(1))-near
    prior=f['penalty']*np.eye(2*n)+f['smooth']*np.kron(laplace,np.eye(2))
    x=np.zeros(n*2)
    for _ in range(f['iterations']):
        robust=weights/np.sqrt(1.+((design@x-y)/f['error'])**2)
        lhs=design.T*robust
        H=lhs@design+prior
        z=lhs@y
        def fun(x):
            grad=H@x
            return 5.e5*np.dot(x,grad-2*z),1.e6*(grad-z)
        sol=minimize(fun,x,jac=True,method='L-BFGS-B',bounds=[(0.,v) for v in opt['maximum']]*n,
                     options=dict(ftol=1.e-12,gtol=1.e-7,maxiter=400))
        if not sol.success or not np.isfinite(sol.x).all():
            raise ValueError('Unresolved sublabial colour fit')
        x=sol.x
    check=controls-np.einsum('ka,bca->kbc',levels,jac)
    return x.reshape(n,2),dict(initial=float(np.average(abs(target.ravel()),weights=weights)),
          predicted=float(np.average(abs(y-design@x),weights=weights)),interaction=float(abs(check).mean()))


def metrics(goal,x,w,h,px):
    import cv2 as cv
    from .transport import LUMA
    from .beard_cut import discrepancy
    from .goatee import directions
    lab=lambda a:cv.cvtColor(np.clip(a,0.,1.).astype('f'),cv.COLOR_RGB2LAB)
    difference=np.linalg.norm(lab(goal)-lab(x),axis=-1)
    out={}
    for k,support in [('fit',~h),('held',h)]:
        mask=support*w
        a=goal@LUMA
        b=x@LUMA
        row=discrepancy(a,b,mask,px)
        direction=directions(a,b,mask,px)
        de=float(np.average(difference,weights=mask))
        out[k]=dict(row,direction=direction,delta=de,score=row['loss']+.011*de+18.*direction)
    return out


def pass_pair(a,b,opt=OPT):
    for part in ['fit','held']:
        ref,x=a[part],b[part]
        if not x['score']<opt['gate'][part]*ref['score']:
            return False
        for key,limit in opt['gate'].items():
            if key not in ('fit','held') and x[key]>ref[key]*limit+1.e-7:
                return False
    return True


def recipes(goal,plates,xy,w,held,px,opt=OPT):
    solutions={}
    plans=[]
    for dose,gain in opt['recipes']:
        if dose not in solutions:
            solutions[dose]=fit(goal,plates,w*(~held),xy,dose,px,opt)
        plans.append((solutions[dose][0]*gain,dose))
    return plans,[dict(amount=k,levels=v[0],estimate=v[1]) for k,v in solutions.items()]


def decision(scores,opt=OPT):
    if len(scores)<2:
        raise ValueError('No common treatment')
    i=min(range(len(scores)),key=lambda j:scores[j]['fit']['score'])
    return dict(index=i,retained=bool(i and pass_pair(scores[0],scores[i],opt)))


def study(src,lab,view,opt=OPT):
    from .feedback import load_rgb
    context=setup(src,view)
    observed=calibrate(src,lab,view,context,opt)
    rect,xy,w,h=footprint(view,opt)
    px=origin(view)[1]
    a,b,c,d=rect
    goal=view['rgb'][b:d,a:c].astype('f')/255.
    def plates(folder):
        q=read(folder/'plan.json')
        original=q['original']
        return np.stack([load_rgb(folder/f'{i:03d}.png',original)[b:d,a:c] for i in range(len(q['trials']))])
    exposures=plates(observed)
    plans,fit_rows=recipes(goal,exposures,xy,w,h,px,opt)
    write(lab/'fit.json',dict(controls=fit_rows,options=opt,version=src.name,sha=digest(observed/'series.json'),
                             calibration=[metrics(goal,u,w,h,px) for u in exposures]))
    trials=steps(src,lab/'solutions',view,context,plans,opt)
    seeds={read(observed/'plan.json')['seed']}
    initial=read(observed/'series.json')[0]
    def trial(stage,variants):
        folder=capture(src,lab/stage,view,variants,stage,opt)
        config=read(folder/'plan.json')
        seed=config['seed']
        image=read(folder/'series.json')[0]
        if seed in seeds or any(image[k]!=initial[k] for k in ('position','lens')):
            raise ValueError('Mismatched camera or repeated sampler')
        seeds.add(seed)
        scores=[metrics(goal,x,w,h,px) for x in plates(folder)]
        chosen=decision(scores,opt)
        write(lab/(stage+'.json'),dict(chosen,seed=seed,size=config['resolution'],measures=scores,
              folder=folder.relative_to(lab).as_posix(),samples=config['samples'],sha=digest(folder/'series.json')))
        print(stage,chosen,np.round([[q[k]['score'] for k in ['fit','held']] for q in scores],6),flush=True)
        return chosen
    selector=trial('screen',trials)
    idx=selector['index']
    result=dict(source=digest(src/'portrait.blend'),choice=idx,control=trials[idx],
                fit=digest(lab/'fit.json'),screen=digest(lab/'screen.json'),qualified=False)
    if idx:
        pair=[trials[0],trials[idx]]
        verify=trial('verification',pair)
        result.update(verification=digest(lab/'verification.json'))
        if verify['retained'] and selector['retained']:
            high=trial('large',pair)
            result.update(large=digest(lab/'large.json'),qualified=high['retained'])
    write(lab/'decision.json',result)
    return result
