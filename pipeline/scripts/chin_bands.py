"""Re-estimate the physical cuticle mix in separate frequency bands, inside the measured range."""
import numpy as np
from . import chin_scatter as c,shaft_sheen as sh
from .common import read,write,digest,ROOT,CP

OPT=read(ROOT/'configs/chin-bands.json')


def energy(a,goal,w,px,controls):
    """Masked, locally normalized convolution and its exact adjoint on a rectangular crop."""
    import cv2 as cv
    shade,detail,pale,penalty=controls
    if (a.ndim!=2 or goal.shape!=a.shape or w.shape!=a.shape or
            not np.isfinite(goal+a+w).all() or not np.all((w>=0.)&(w<=1.)) or w.sum()<=0.
            or min(controls)<0. or px<=0.):
        raise ValueError('Invalid measured response')
    w=np.asarray(w,'d')
    def operator(sigma):
        def filt(x):
            return cv.GaussianBlur(x,(0,0),sigma*px,borderType=cv.BORDER_CONSTANT)
        div=1./np.maximum(1.e-8,filt(w))
        return lambda x:div*filt(x*w),lambda x:w*filt(x*div)
    L,Lt=operator(3.3)
    H,Ht=operator(1.48)
    fine=goal-H(goal)
    bright=np.maximum(0.,fine-.027)
    def objective(image):
        diff=image-goal
        field=L(diff)
        texture=image-H(image)
        high=texture-fine
        point=texture>.027
        residual=np.maximum(0.,texture-.027)-bright
        loss=.5*np.sum(w*(diff**2+shade*field**2+detail*high**2+pale*residual**2))
        term=w*(detail*high+pale*residual*point)
        return loss,w*diff+shade*Lt(w*field)+term-Ht(term)
    return objective


def fit(M,a,goal,w,px,controls):
    from scipy.optimize import minimize
    if (M.shape[0]!=w.size or not np.isfinite(M.data).all() or
            not np.isfinite(controls).all() or np.any(M.data<0.)):
        raise ValueError('Corrupted scattering measurements')
    objective=energy(a,goal,w,px,controls)
    m2=M.power(2)
    support=m2.T@w.ravel()
    ids=np.flatnonzero(support>1.e-8)
    if not len(ids):
        raise c.Weak('No overlap with training region')
    mat=M[:,ids]
    # Penalise excursions into unobserved areas in proportion to optical energy.
    atten=controls[-1]+.58*(m2.T@(1.-w.ravel()))[ids]
    def fn(x):
        loss,g=objective(a+(mat@x).reshape(a.shape))
        param=atten*x
        return loss+.5*x@param,mat.T@g.ravel()+param
    zero=np.zeros(len(ids))
    fit=minimize(fn,zero,jac=True,method='L-BFGS-B',bounds=[(0.,1.)]*len(ids),
           options=dict(maxiter=340,ftol=1.e-12,gtol=1.e-7))
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError('Band fit failed to converge')
    x=np.zeros(M.shape[1])
    x[ids]=fit.x
    return x,dict(before=float(fn(zero)[0]),after=float(fit.fun),samples=int(len(ids)),
                  steps=int(fit.nit),saturated=int((x>=1.).sum()))


def choose(rows,opt=OPT):
    ref=rows[0]['fit']
    eligible=[0]+[i for i,q in enumerate(rows) if i and all(
              q['fit'][k]<=ref[k]*limit for k,limit in opt['fit_change'].items())]
    return min(eligible,key=lambda j:rows[j]['fit']['loss'])


def candidates(ctx,origin,lab,opt,run):
    from .feedback import load_rgb
    from .transport import LUMA
    a,b,u,v=ctx['area']
    def src(i):
        return load_rgb(origin/f'{i:03d}.png')[b:v,a:u].astype('d')@LUMA
    base=src(0)
    detector=c.OPT['detector']
    M=c.isolate(ctx['A'],ctx['groups'],[src(i+1)-base for i in range(len(ctx['groups']))],detector['excess'])
    saved=ctx['base']
    rows=[c.trial(lab,'candidate-00',[0,0.],saved,saved,run)]
    stats=[]
    amp=detector['probe']
    for j,pars in enumerate(opt['models'],1):
        val,step=fit(M,base,ctx['goal'],ctx['support'],ctx['px'],pars)
        val[val<opt['threshold']]=0.
        stats.append(dict(step,active=int(np.sum(val>0))))
        for f in opt['levels']:
            if not 0.<f<=1.:
                raise ValueError('Cannot extrapolate past the actual Cycles measurements')
            weights=c.extend(saved,ctx['ids'],val*amp,f)
            rows.append(c.trial(lab,f'candidate-{len(rows):02d}',[j,f],saved,weights,run))
    return rows,stats


def study(src,lab,view,opt=OPT,run=True):
    prev=src.parent/'p227_scatter/bench'
    if not (prev/'decision.json').is_file():
        raise c.Weak('Isolated hair calibration unavailable')
    first=read(prev/'decision.json')
    if first['source']!=digest(src/'portrait.blend'):
        raise c.Weak('Previous treatment was accepted. The light response is no longer valid')
    ctx,initial,origin=c.calibrate(src,prev,view,run=False)
    if (first['proofs']['probe']!=dict(series=digest(origin/'series.json'),plan=digest(origin/'plan.json'))
         or first['initial']!=initial):
        raise ValueError('Unverified baseline for the band response')
    rows,stats=candidates(ctx,origin,lab,opt,run)
    scores={}
    proofs=dict(probe=first['proofs']['probe'])
    def frame(key,trials):
        place=c.capture(src,lab,view,initial,trials,key,opt,run)
        proofs[key]=dict(series=digest(place/'series.json'),plan=digest(place/'plan.json'))
        scores[key]=sh.measure(view,place)
        if run:
            print(key,[[round(q[v]['loss'],6) for v in ('fit','held')] for q in scores[key]],flush=True)
    if run:
        print('Scale components',stats,flush=True)
    frame('screen',rows)
    i=choose(scores['screen'],opt)
    ok=False
    if i:
        for key in ('verification','large'):
            frame(key,[rows[0],rows[i]])
        ok=bool(sh.better(scores['screen'][0],scores['screen'][i]) and
                 sh.better(*scores['verification']) and sh.better(*scores['large']))
    result=dict(source=first['source'],initial=initial,control=rows[i],choice=i,proofs=proofs,
                qualified=ok,models=stats,scores=scores)
    doc=lab/'decision.json'
    if run and not doc.is_file():
        write(doc,result)
    if read(doc)!=result:
        raise ValueError('Could not reproduce the band fit')
    return result


def proposal(parent,folder,cfg,view):
    """Keep all 3D points and radii fixed. Fit a physical pigment response with zero weight on unseen pixels and separate losses for brightness, detail and fine pale whiskers."""
    lab=folder/'bench'
    info=study(parent,lab,view,run=not (lab/'decision.json').exists())
    if not info['choice'] or not info['control']['active']:
        raise c.Weak('No sufficiently supported band-limited reflection')
    edit=c.spec(lab,info)
    cfg['native']=dict(chin_bands=edit)
    return dict(edit=edit,screened=info['qualified'],active=info['control']['active'],
                models=info['models'])


def audit(parent,folder):
    from .analyze_photos import selected
    from .whorl_fit import data
    lab=folder/'bench'
    info=study(parent,lab,selected()[0],run=False)
    edit=c.spec(lab,info)
    prep=read(folder/'prepared.json')
    proof=prep['statistics']
    cfg=read(folder/'params.json')['native']['chin_bands']
    record=read(folder/'changes.json')['updates']
    initial=np.load(CP/info['initial']['file'])
    control=info['control']
    init=data(parent)
    expected=dict(edit=edit,screened=info['qualified'],active=control['active'],models=info['models'])
    if (cfg!=edit or record!=expected or proof['influence']!=control['weights']['sha']
          or proof['updated']!=control['active'] or proof['settings']!=control['params']
          or proof['n']!=len(initial) or proof['existing']!=np.count_nonzero(initial)
          or prep['physical']['count']!=init[1].size or len(prep['physical']['geometry'])!=64
          or not all(np.array_equal(x,y) for x,y in zip(init,data(folder),strict=True))):
        raise ValueError('Changed geometry or response in the saved scene')
    return dict(changed=control['active'],qualified=info['qualified'],points=int(init[1].size),
                held=[q['held']['loss'] for q in info['scores']['large']])


def stage():
    from .native_selection import build
    return build('chin_scatter','chin_bands',228,'bands',
             'chin_scatter probe_chin_scatter probe_relay optical_series shaft_sheen root_pigment '
             'sub_labial whorl_fit goatee strand_bundle coverage raster anchor camera pigment_delta',
             ['shaft-sheen','root-pigment','sub-labial','goatee','anchor','chin-scatter','chin-bands'],
             c.criterion,audit)


def main():
    from .native_pass import perform
    return perform('chin_scatter','chin_bands','p228_bands',proposal,c.criterion,
                   'front face left45 right45 left90 right90 eye',c.Weak)


if __name__=='__main__':
    main()
