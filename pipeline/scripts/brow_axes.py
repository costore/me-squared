"""Two-resolution brow reflectance measurement with a prior on oblique image gradients."""
import cv2 as cv
import numpy as np
from . import brow_inverse as inv,brow_vectors as b,facial_fibres as ff
from .common import CP,ROOT,read,write,digest

OPT=read(ROOT/'configs/brow-axes.json')


def retrieve(catalog,links):
    seen=set()
    out=[]
    for info in links:
        name,i=info['ring'],info['index']
        rows=catalog[name]
        if ((name,i) in seen or i<0 or i>=len(rows)
              or rows[i].get('finish')!=rows[0].get('finish')):
            raise ValueError('Conflicting control or modified bristle shader')
        seen.add((name,i))
        out.append(rows[i])
    return out


def calibrate(src,lab,view,run=True,opt=OPT):
    ctx=ff.geometry(src,view,'brows')
    baseline=src.parent/'p231_response/bench/decision.json'
    if not baseline.exists() or read(baseline)['source']!=digest(src/'portrait.blend'):
        raise ff.Weak('Candidate belongs to a different brow treatment')
    bank={k:read(src.parent/folder/'bench'/k/'plan.json')['trials']
          for k,folder in [('probe','p229_vectors'),('screen','p230_mass')]}
    rows=retrieve(bank,[dict(ring=name,index=i) for name,i in opt['trials']])
    folder=b.capture(src,lab,ctx,rows,'measurement',run,opt)
    return ctx,folder


def direction(image,w,px):
    """Discourage creating edges transverse to a visible shaft. Consult only the baseline rendering."""
    kernel=np.array([[-.5,0.,.5]])
    def D(x,k):
        return cv.filter2D(x,cv.CV_64F,k,borderType=cv.BORDER_CONSTANT)
    def smear(x):
        return inv.smooth(x,.76*px)
    # Do not treat the crop boundary against zero padding as a strand.
    pad=int(np.ceil(3.3*px))+1
    support=np.zeros_like(w,dtype='d')
    support[pad:-pad,pad:-pad]=w[pad:-pad,pad:-pad]
    source=smear(np.asarray(image,'d'))
    gx,gy=D(source,kernel),D(source,kernel.T)
    inv_norm=1./np.sqrt(gx**2+gy**2+(.019/px)**2)
    a,b=-gy*inv_norm,gx*inv_norm
    def penalty(d):
        u=smear(d)
        rate=a*D(u,kernel)+b*D(u,kernel.T)
        v=support*rate
        return .5*np.sum(v*rate),-smear(D(v*a,kernel)+D(v*b,kernel.T))
    return penalty


def elect(a,large):
    if not a or len(a)!=len(large):
        raise ValueError('No matching coverage')
    worst=lambda j:max(q[j]['fit']['total']/q[0]['fit']['total'] for q in (a,large))
    return min(range(len(a)),key=worst)


def solve(ctx,frames,pars):
    from scipy.optimize import minimize
    orient,power,decay,prior,guard=pars
    width=ctx['r'][ctx['ids']].max(axis=1).astype('d')
    maximum=np.minimum(1.14,inv.OPT['cap']/width-1.)
    support=ctx['primary']
    w=support*(~ctx['held'])
    routines=[]
    regularizer=np.zeros(len(width))
    for J,base in frames:
        if J.shape!=(base.size,len(width)) or base.shape!=w.shape or np.any(J.data>0.):
            raise ValueError('Invalid registered measurement')
        square=J.power(2)
        within=square.T@w.ravel()
        outside=square.T@(1.-w.ravel())
        regularizer+=decay*within+1.93*outside+prior*np.mean(within)+1.e-7
        obj=inv.mismatch(ctx['photo'],w,ctx['px'],orient,power)
        penalty=direction(base,support,ctx['px'])
        routines.append((J,base,obj,penalty))
    if len(routines)!=2 or min(maximum)<0 or min(pars)<0.:
        raise ValueError('Two exposures required to solve registered light changes')
    def fn(x):
        g=regularizer*x
        total=.5*x@g
        for J,base,obj,penalty in routines:
            d=(J@x).reshape(w.shape)
            error,adjoint=obj(base+d)
            shift,perp=penalty(d)
            total+=error+guard*shift
            g+=J.T@(adjoint+guard*perp).ravel()
        return total,g
    zero=np.zeros(len(width))
    r=minimize(fn,zero,jac=True,method='L-BFGS-B',bounds=[(-.64,x) for x in maximum],
               options=dict(maxiter=360,gtol=1.e-6,ftol=1.e-11,maxcor=15))
    if not r.success or not np.isfinite(r.x).all():
        raise ValueError('Convergence failure with two matched renders')
    return r.x,dict(before=float(fn(zero)[0]),after=float(r.fun),iterations=int(r.nit))


def systems(src,ctx,folder):
    from .chin_scatter import basis
    native,small,proof=inv.build(src,ctx)
    (input_train,_),(input_confirm,_),_,_=inv.measurements(src,ctx)
    cfg=inv.OPT['response']
    rows=read(folder/'plan.json')['trials']
    output=b.images(ctx,folder)
    ids=ctx['ids']
    gains=[]
    for row in rows:
        ref=row['groom']
        data=CP/ref['file']
        if digest(data)!=ref['sha']:
            raise ValueError('Replaced 4K mask')
        with np.load(data) as state:
            amplitude=state['r'][ids,0].astype('d')/ctx['r'][ids,0]-1.
            if not np.array_equal(state['p'],ctx['p']) or not np.array_equal(state['c'],ctx['c']):
                raise ValueError('Guide or pigment changed before measuring the larger exposure')
            gains.append(amplitude)
    if not np.array_equal(gains[1:],np.vstack([input_train,input_confirm])) or np.any(gains[0]):
        raise ValueError('Mismatched optical series for the two image scales')
    w=ctx['primary']
    n=len(input_train)
    diff=output[1:]-output[0]
    training,confirm=diff[:n],diff[n:]
    best=float('inf')
    tests=[]
    for width in cfg['width']:
        A=basis(ctx['xy'],ctx['d'],w.shape,width*ctx['px'],2)
        for sigma in cfg['blur']:
            M=inv.attenuation(A,input_train,training,sigma*ctx['px'],cfg['ridge'])
            guess=(M@input_confirm.T).T.reshape(confirm.shape)
            residual=float(np.sqrt(np.sum(w*(guess-confirm)**2)/np.sum(w*confirm**2)))
            if residual<best:
                best=residual
                chosen=M
            tests.append(dict(width=width,local=sigma,relative_rmse=residual))
    if not np.isfinite(best) or best>=cfg['predict']:
        raise ff.Weak('Insufficient full-size attenuation transfer '+str(best))
    audit=dict(native=proof,large=dict(tests=tests,relative_rmse=best),
               relative_rmse=[proof['relative_rmse'],best])
    return [(native,small),(chosen,output[0])],audit


def variants(src,lab,ctx,folder,run,opt=OPT):
    models,record=systems(src,ctx,folder)
    solves=[solve(ctx,models,parameters) for parameters in opt['models']]
    fit=dict(record,fits=[result for _,result in solves])
    ids=ctx['ids']
    trials=[]
    for i,params in enumerate(opt['span']):
        model,level=params
        radii=ctx['r'].copy()
        if model:
            step=solves[model-1][0]*level
            limit=inv.OPT['cap']/radii[ids].max(axis=1)
            radii[ids]*=np.clip(1.+step,.32,limit)[:,None]
        if not run and not (lab/'guides'/f'{i:03d}.npz').is_file():
            raise ValueError('Missing calibrated radius data')
        spec=ff.store(lab/'guides',i,'brows',ctx['p'],radii,ctx['c'],ctx['roots'],dict(controls=params))
        trials.append(dict(params=params,groom=spec))
    return trials,fit


def study(src,lab,view,run=True,opt=OPT):
    ctx,folder=calibrate(src,lab,view,run,opt)
    trials,model=variants(src,lab,ctx,folder,run,opt)
    if run:
        print('Two-scale prediction',model['native']['relative_rmse'],model['large']['relative_rmse'],
              model['fits'],flush=True)
    def proof(path):
        return dict(series=digest(path/'series.json'),plan=digest(path/'plan.json'))
    proofs=dict(measurement=proof(folder))
    measured={}
    def record(stage,items):
        place=b.capture(src,lab,ctx,items,stage,run,opt)
        proofs[stage]=proof(place)
        measured[stage]=[b.scores(ctx,x) for x in b.images(ctx,place)]
        if run:
            print(stage,[[round(q[k]['total'],6) for k in ('fit','held')] for q in measured[stage]],flush=True)
    for stage in ('screen','print_screen'):
        record(stage,trials)
    i=elect(measured['screen'],measured['print_screen'])
    ok=False
    if i:
        for stage in ('verification','large'):
            record(stage,[trials[0],trials[i]])
        ok=all(b.passes(items[0],items[i if k.endswith('screen') else 1]) for k,items in measured.items())
    info=dict(source=digest(src/'portrait.blend'),choice=i,qualified=ok,control=trials[i],
              calibration=model,proofs=proofs,scores=measured)
    doc=lab/'decision.json'
    if run and not doc.exists():
        write(doc,info)
    if read(doc)!=info:
        raise ValueError('Changed large-scale attenuation study')
    return info


def proposal(parent,folder,cfg,view):
    """Calibrate the same physical eyebrow width changes from native and high-resolution renders. Preserve original crossing directions and all roots. Require agreement of fresh exposures at both scales."""
    return inv.proposal(parent,folder,cfg,view,'brow_axes',study)


def audit(parent,folder):
    return inv.audit(parent,folder,'brow_axes',study)


def stage():
    from .native_selection import build
    return build('brow_inverse','brow_axes',232,'axes',
           'brow_inverse probe_brow_inverse brow_vectors probe_brow_vectors brow_scatter brow_albedo '
           'probe_relay optical_series root_pigment facial_fibres probe_facial_fibres strand_balance '
           'coded_fibres goatee coverage raster anchor camera pigment_delta chin_scatter strand_bundle',
           ['brow-axes','brow-inverse','brow-vectors','brow-scatter','brow-albedo','root-pigment','goatee',
            'strand-balance','strand-codes','anchor','chin-scatter'],b.criterion,audit)


def main():
    from .native_pass import perform
    return perform('brow_inverse','brow_axes','p232_axes',proposal,b.criterion,
                   'front face left45 right45 left90 right90 eye',ff.Weak)


if __name__=='__main__':
    main()
