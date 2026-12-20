"""Estimate per-guide optical attenuation from real Cycles exposures, including local orientation loss."""
import cv2 as cv
import numpy as np
from . import brow_vectors as b,facial_fibres as ff
from .common import CP,ROOT,read,write,digest

OPT=read(ROOT/'configs/brow-inverse.json')


def smooth(x,s):
    return cv.GaussianBlur(x,(0,0),float(s),borderType=cv.BORDER_CONSTANT)


def attenuation(base,levels,changes,sigma,ridge):
    """Fit sign-constrained local absorption to screen-space areas of known physical hair deltas."""
    if (changes.ndim!=3 or levels.shape!=(len(changes),base.shape[1])
          or changes[0].size!=base.shape[0] or min(sigma,ridge)<=0.
          or not all(np.isfinite(x).all() for x in (levels,changes,base.data))):
        raise ValueError('Unpaired optical derivatives')
    expected=(base@levels.T).T.reshape(changes.shape)
    factor=smooth(np.sum(changes*expected,axis=0),sigma)/(ridge+smooth(np.sum(expected**2,axis=0),sigma))
    J=base.multiply(np.clip(factor,-.64,0.).reshape(-1,1)).tocsc()
    J.eliminate_zeros()
    return J


def mismatch(goal,weight,px,orient,power):
    """Differentiate the two components of the normalized, doubled-angle structure tensor."""
    w=np.asarray(weight,'d')
    ref=np.asarray(goal,'d')
    if (w.shape!=ref.shape or np.sum(w)<=0. or w.min()<0. or min(orient,power)<0. or px<=0.):
        raise ValueError('Invalid luminance region')
    def op(s):
        den=1./np.maximum(1.e-6,smooth(w,s*px))
        return lambda x:smooth(w*x,s*px)*den,lambda v:w*smooth(v*den,s*px)
    blur,back=op(.76)
    local,adjoint=op(1.45)
    large,reverse=op(5.3)
    sector,inverse=op(2.25)
    fx=np.array([[-.5,0.,.5]])
    def step(x,k):
        return cv.filter2D(x,cv.CV_64F,k,borderType=cv.BORDER_CONSTANT)
    def tensor(x):
        s=blur(x)
        u,v=step(s,fx),step(s,fx.T)
        norm=1./(sector(u*u+v*v)+(.018/px)**2)
        return sector(u*u-v*v)*norm,sector(2.*u*v)*norm,u,v,norm
    rx,ry=tensor(ref)[:2]
    reference=ref-local(ref)
    def length(x):
        return np.sqrt(np.sum(w*x*x)+1.e-12)
    scale=length(reference)
    def robust(z,k=.064):
        norm=np.sqrt(z*z+k*k)
        return k*np.sum(w*(norm-k)),(k*w*z)/norm
    def f(image):
        e=image-ref
        loss,g=robust(e)
        coarse,v=robust(large(e))
        loss+=1.62*coarse
        g+=1.62*reverse(v)
        detail=image-local(image)
        fine,u=robust(detail-reference,.042)
        loss+=1.63*fine
        norm=length(detail)
        loss+=.5*power*(norm-scale)**2
        h=1.63*u+power*(norm-scale)/norm*(w*detail)
        g+=h-adjoint(h)
        if orient:
            ax,ay,x,y,div=tensor(image)
            valx,dx=robust(ax-rx,.25)
            valy,dy=robust(ay-ry,.25)
            damp=orient*.023
            loss+=damp*(valx+valy)
            dt=-inverse((dx*ax+dy*ay)*div)
            da,db=inverse(dx*div),inverse(dy*div)
            gx=2.*(x*(da+dt)+y*db)
            gy=2.*(y*(dt-da)+x*db)
            g-=damp*back(step(gx,fx)+step(gy,fx.T))
        return loss,g
    return f


def solve(J,image,goal,w,px,radius,pars,opt=OPT):
    from scipy.optimize import minimize
    orient,power,decay,prior=pars
    objective=mismatch(goal,w,px,orient,power)
    bound=np.minimum(1.12,opt['cap']/radius-1.)
    if J.shape!=(image.size,len(radius)) or min(bound)<0. or min(prior,decay)<0.:
        raise ValueError('Inconsistent calibre or optical domain')
    w2=J.power(2)
    measured=w2.T@w.ravel()
    absent=w2.T@(1.-w.ravel())
    reg=decay*measured+1.46*absent+prior*np.mean(measured)+1.e-7
    def f(x):
        loss,d=objective(image+(J@x).reshape(image.shape))
        grad=reg*x
        return loss+.5*x@grad,J.T@d.ravel()+grad
    zero=np.zeros(J.shape[1])
    result=minimize(f,zero,jac=True,method='L-BFGS-B',bounds=[(-.61,hi) for hi in bound],
                    options=dict(maxiter=370,ftol=1.e-11,gtol=1.e-6,maxcor=14))
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError('Unstable material solution '+str(result.message))
    return result.x,dict(before=float(f(zero)[0]),after=float(result.fun),steps=int(result.nit))


def measurements(src,ctx,opt=OPT):
    """Use only control pairs changing radius. Retain complete proof of calibration exposures."""
    from .optical_series import check
    controls=opt['response']
    source=digest(src/'portrait.blend')
    obs=[]
    validation=[]
    base=[]
    refs=[]
    ids=ctx['ids']
    for point,stage,train,hold in [('p229_vectors','probe',[5,6],[]),
              ('p230_mass','screen',controls['fit'],controls['confirm'])]:
        previous=src.parent/point/'bench'
        if not (previous/'decision.json').is_file():
            raise ff.Weak('No calibrated prior brow footage')
        proof=read(previous/'decision.json')
        folder=previous/stage
        plan=read(folder/'plan.json')
        series=read(folder/'series.json')
        if proof['source']!=source:
            raise ff.Weak('Cannot transfer radiance to another scene')
        if (not check(folder,series) or plan['model']!=source or plan['rect']!=ctx['rect']
             or plan['resolution']!=plan['original'] or proof['proofs'][stage]!=dict(
                series=digest(folder/'series.json'),plan=digest(folder/'plan.json'))):
            raise ValueError('Unverified brow calibration')
        refs.append(proof['proofs'][stage])
        frames=b.images(ctx,folder)
        base.append(frames[0])
        for i in [0]+train+hold:
            trial=plan['trials'][i]
            spec=trial['groom']
            path=CP/spec['file']
            if (digest(path)!=spec['sha'] or series[i]['geometry']['audit']['sha']!=spec['sha']
             or trial.get('finish')!=plan['trials'][0].get('finish')):
                raise ValueError('Unverified optical source')
            with np.load(path) as f:
                gain=f['r'][ids,0].astype('d')/ctx['r'][ids,0]-1.
                expected=ctx['r'].astype('d').copy()
                expected[ids]*=1.+gain[:,None]
                if (not np.array_equal(ctx['p'],f['p']) or not np.array_equal(ctx['c'],f['c'])
                       or not np.allclose(f['r'],expected,atol=1.e-7,rtol=0.)):
                    raise ValueError('Only pure changes of radius can calibrate optical density')
            if i:
                dest=obs if i in train else validation
                dest.append((gain,frames[i]-frames[0]))
    def stacked(items):
        return [np.stack(t) for t in zip(*items)]
    return stacked(obs),stacked(validation),np.mean(base,axis=0),refs


def build(src,ctx,opt=OPT):
    from .chin_scatter import basis
    obs,confirm,base,refs=measurements(src,ctx,opt)
    level,check=confirm
    w=ctx['primary']
    cfg=opt['response']
    px=ctx['px']
    reference=np.sum(w*check**2)
    tests=[]
    J=None
    best=float('inf')
    for width in cfg['width']:
        support=basis(ctx['xy'],ctx['d'],base.shape,width*px,2)
        for sigma in cfg['blur']:
            M=attenuation(support,*obs,sigma*px,cfg['ridge'])
            model=(M@level.T).T.reshape(check.shape)
            residual=float(np.sqrt(np.sum(w*(check-model)**2)/reference))
            tests.append(dict(width=width,local=sigma,relative_rmse=residual))
            if residual<best:
                best=residual
                J=M
    if not np.isfinite(best) or best>=cfg['predict']:
        raise ff.Weak('Relative optical prediction error '+str(best))
    return J,base,dict(tests=tests,calibration=refs,relative_rmse=best)


def solutions(src,ctx,opt=OPT):
    J,base,fit=build(src,ctx,opt)
    fitting=ctx['primary']*(~ctx['held'])
    radius=ctx['r'][ctx['ids']].max(axis=1).astype('d')
    def solve_one(pars):
        return solve(J,base,ctx['photo'],fitting,ctx['px'],radius,pars,opt)
    steps=[solve_one(p) for p in opt['fits']]
    return np.stack([v[0] for v in steps]),dict(fit,fits=[v[1] for v in steps])


def recipes(src,lab,ctx,run,opt=OPT):
    vectors,calibration=solutions(src,ctx,opt)
    rows=[]
    for i,params in enumerate(opt['controls']):
        curve,gain=params
        factor=1.+gain*vectors[curve-1]
        ids=ctx['ids']
        radii=ctx['r'].copy()
        if curve:
            cap=opt['cap']/radii[ids].max(axis=1)
            radii[ids]*=np.clip(factor,.32,cap)[:,None]
        if not run and not (lab/'guides'/f'{i:03d}.npz').is_file():
            raise ValueError('Missing physical calibre estimate')
        spec=ff.store(lab/'guides',i,'brows',ctx['p'],radii,ctx['c'],ctx['roots'],dict(controls=params))
        rows.append(dict(groom=spec,params=params))
    return rows,calibration


def study(src,lab,view,run=True,opt=OPT):
    ctx=ff.geometry(src,view,'brows')
    trials,calibration=recipes(src,lab,ctx,run,opt)
    if run:
        print('Measured projection',calibration['relative_rmse'],calibration['fits'],flush=True)
    proofs={}
    values={}
    def expose(stage,items):
        folder=b.capture(src,lab,ctx,items,stage,run,opt)
        proofs[stage]=dict(series=digest(folder/'series.json'),plan=digest(folder/'plan.json'))
        values[stage]=[b.scores(ctx,x) for x in b.images(ctx,folder)]
        if run:
            print(stage,[[round(row[k]['total'],6) for k in ('fit','held')] for row in values[stage]],flush=True)
    expose('screen',trials)
    i=b.choose(values['screen'])
    ok=False
    if i:
        for stage in ('verification','large'):
            expose(stage,[trials[0],trials[i]])
        ok=bool(b.passes(values['screen'][0],values['screen'][i]) and b.passes(*values['verification'])
                      and b.passes(*values['large']))
    result=dict(source=digest(src/'portrait.blend'),choice=i,qualified=ok,control=trials[i],
           calibration=calibration,proofs=proofs,scores=values)
    doc=lab/'decision.json'
    if run and not doc.exists():
        write(doc,result)
    if read(doc)!=result:
        raise ValueError('Unconfirmed physical-estimation study')
    return result


def proposal(parent,folder,cfg,view,key='brow_inverse',calibrate=study):
    """Use radiometric changes observed in prior Cycles trials to predict per-guide attenuation and fit the physical radius. Minimize directional and spectral error while keeping all follicles, points and pigments fixed."""
    from .brow_scatter import persist,finish
    lab=folder/'bench'
    info=calibrate(parent,lab,view,run=not (lab/'decision.json').exists())
    if not info['choice']:
        raise ff.Weak('No useful texture improvement')
    ctx=ff.geometry(parent,view,'brows')
    values=b.unpack(info)
    guard=b.physics(ctx,*values)
    if guard['moved'] or guard['color_edits'] or not guard['width_edits']:
        raise ValueError('Control changed features other than calibre')
    persist(folder,cfg,*values,finish(cfg,0.))
    edit=b.recipe(lab,info)
    cfg['native']={key:edit}
    return dict(edit=edit,geometry=guard,screened=info['qualified'],
                relative_error=info['calibration']['relative_rmse'])


def audit(parent,folder,key='brow_inverse',calibrate=study):
    from .coverage import read_hair
    from .analyze_photos import selected
    import hashlib
    view=selected()[0]
    lab=folder/'bench'
    record=calibrate(parent,lab,view,run=False)
    values=b.unpack(record)
    cfg=read(folder/'params.json')
    paint=cfg['optical_scene']['filament']['brows']
    final=(*read_hair(folder,'brows'),np.load(CP/paint['file']))
    guard=b.physics(ff.geometry(parent,view,'brows'),*values)
    edit=b.recipe(lab,record)
    previous=read(folder/'changes.json')['updates']
    result=read(folder/'prepared.json')['statistics']
    r=values[1]
    calibre=hashlib.sha256(np.ascontiguousarray(r.ravel()*.001,'f').tobytes()).hexdigest()
    if (not all(np.array_equal(x,y) for x,y in zip(values,final,strict=True))
          or guard['moved'] or guard['color_edits'] or not guard['width_edits']
          or cfg['native'][key]!=edit or paint['sha']!=digest(CP/paint['file'])
          or previous!=dict(edit=edit,geometry=guard,screened=record['qualified'],
                            relative_error=record['calibration']['relative_rmse'])
          or result['n']!=len(r) or result['samples']!=r.size or result['calibre']!=calibre
          or result['control']!=record['control']['groom']['sha'] or len(result['fixed'])!=64):
        raise ValueError('Mismatch between measured and installed curve response')
    return dict(geometry=guard,qualified=record['qualified'],
                held=[q['held']['total'] for q in record['scores']['large']])


def stage():
    from .native_selection import build
    return build('brow_distribution','brow_inverse',231,'response',
           'brow_vectors probe_brow_vectors brow_scatter brow_albedo probe_relay optical_series '
           'root_pigment facial_fibres probe_facial_fibres strand_balance coded_fibres goatee '
           'coverage raster anchor camera pigment_delta chin_scatter strand_bundle',
           ['brow-inverse','brow-vectors','brow-scatter','brow-albedo','root-pigment','goatee',
            'strand-balance','strand-codes','anchor','chin-scatter'],b.criterion,audit)


def main():
    from .native_pass import perform
    return perform('brow_distribution','brow_inverse','p231_response',proposal,b.criterion,
                   'front face left45 right45 left90 right90 eye',ff.Weak)


if __name__=='__main__':
    main()
