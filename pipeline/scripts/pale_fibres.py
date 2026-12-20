"""Invert paired changes in actual Cycles photosite values along visible pale whiskers."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import shaft_sheen as sh

OPT=dict(sh.OPT,**read(ROOT/'configs/pale-fibres.json'))


def partition(xy,w,shape,px,opt=OPT):
    """Attribute each illuminated sample to nearby guide segments, not hidden dark hairs."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    ids=np.flatnonzero(w>1.e-4)
    if not len(ids) or not np.isfinite(xy).all() or px<=0:
        raise ValueError('Missing measured hairs')
    v=xy[ids]
    s=opt['subsamples']
    t=np.arange(s)/s
    points=v[:,:-1,None,:]+t[None,None,:,None]*np.diff(v,axis=1)[:,:,None,:]
    points=np.concatenate([points.reshape(len(v),-1,2),v[:,-1:]],axis=1)
    centers=cKDTree(points.reshape(-1,2))
    y,x=np.indices(shape)
    grid=cKDTree(np.column_stack([x.ravel(),y.ravel()]))
    matrix=grid.sparse_distance_matrix(centers,px*opt['radius'],output_type='coo_matrix')
    rows=matrix.row
    cols=matrix.col//points.shape[1]
    distance=np.exp(-.5*(matrix.data/(px*opt['falloff']))**2)
    values=distance*w[ids[cols]]
    B=coo_matrix((values,(rows,cols)),shape=(x.size,len(ids))).tocsr()
    return ids,B.multiply(1./np.maximum(1.e-8,B.sum(1).A)).tocsr()


def estimate(B,base,light,goal,valid,px,opt=OPT):
    from .regions import blur
    from scipy.optimize import minimize
    if (base.shape!=goal.shape or light.shape!=base.shape or valid.shape!=base.shape
          or B.shape[0]!=base.size or valid.sum()<360. or np.any(valid<0.)):
        raise ValueError('Unregistered response images')
    weights=valid.astype('d')
    def detail(y):
        d=opt['blur']*px
        return y-blur(y*weights,d)/np.maximum(1.e-8,blur(weights,d))
    response=np.maximum(0.,light-base)
    delta=np.maximum(0.,detail(light)-detail(base))
    use=(weights>.02)&(response>.009)&(delta>.008)
    ids=np.where(use.ravel())[0]
    if len(ids)<10 or not np.isfinite(response).all():
        raise ValueError('Insufficient measured pale shaft scattering')
    gain=(.29*response+.71*delta)[use]
    target=(.29*(goal-base)+.71*(detail(goal)-detail(base)))[use]
    A=B[ids].multiply(gain[:,None]).toarray()
    w=weights[use]
    if not np.isfinite(A).all() or np.max(abs(A))<.014:
        raise ValueError('The requested exposure does not illuminate the guides')
    power=(w[:,None]*A**2).sum(0)
    reg=opt['regularization']+power*.026
    prior=opt['prior']
    x=np.full(A.shape[1],prior)
    for _ in range(opt['iterations']):
        r=(A@x-target)/opt['noise']
        weight=w/np.sqrt(1.+r*r)
        H=(A.T*weight)@A+np.diag(reg)
        f=(A.T*weight)@target+reg*prior
        def fun(v):
            g=H@v
            return 5.e3*np.dot(v,g-2.*f),1.e4*(g-f)
        sol=minimize(fun,x,jac=True,bounds=[(0.,1.)]*len(x),method='L-BFGS-B',
                 options=dict(maxiter=512,ftol=1.e-12))
        if not sol.success or not np.isfinite(sol.x).all():
            raise ValueError('Unresolved guide control fit')
        x=sol.x
    return x,dict(before=float(np.average(abs(target),weights=w)),
          after=float(np.average(abs(A@x-target),weights=w)),traced=len(x),
          sensitive=int((power>opt['regularization']).sum()),samples=len(target))


def propose(w,ids,x,gain):
    mask=np.zeros(len(w),'f')
    mask[ids]=w[ids]*np.clip(x*gain,0.,1.)
    return mask


def fit(src,source,view,zone,opt=OPT):
    from .transport import LUMA
    from .camera import Camera
    from .feedback import load_rgb
    from .optical_series import check
    which=opt['response']
    doc=read(source/'screen/plan.json')
    series=read(source/'screen/series.json')
    ref=doc['trials'][0]
    probe=doc['trials'][which]
    (a,b,c,d),w,h,px=sh.region(view,zone,opt)
    if (not check(source/'screen',series) or doc['zone']!=zone or doc['model']!=digest(src/'portrait.blend')
          or probe['params']!=opt['parameters'] or ref['field']!=probe['field'] or any(ref['params'][:2])
          or ref['field']['sha']!=digest(CP/ref['field']['file'])
          or ref['groom']['sha']!=digest(CP/ref['groom']['file'])):
        raise ValueError('Inconsistent pale fibre calibration')
    with np.load(CP/ref['groom']['file']) as z:
        xy=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0]).project(z['p'])-.5-[a,b]
    support=np.load(CP/ref['field']['file'])
    goal=view['rgb'][b:d,a:c].astype('f')/255.@LUMA
    base,light=[load_rgb(source/'screen'/f'{i:03d}.png')[b:d,a:c]@LUMA for i in [0,which]]
    ids,B=partition(xy,support,h.shape,px,opt)
    values,proof=estimate(B,base,light,goal,w*(~h),px,opt)
    return ref,support,ids,values,proof


def controls(src,source,lab,view,zone,opt=OPT):
    ref,w,ids,u,proof=fit(src,source,view,zone,opt)
    doc=dict(sha=digest(source/'screen/series.json'),active=ids,weight=u,summary=proof,settings=opt)
    write(lab/'inversion.json',doc)
    trials=[]
    for i,gain in enumerate(opt['levels']):
        curve=propose(w,ids,u,gain)
        path=lab/f'gain{i:02d}.npy'
        if not path.exists():
            np.save(path,curve)
        if not np.array_equal(np.load(path),curve):
            raise ValueError('Different response weights')
        field=dict(file=path.relative_to(CP).as_posix(),sha=digest(path),active=int((curve>0).sum()))
        params=opt['parameters'].copy()
        if not gain:
            params[1]=0.
        trials.append(dict(params=params,field=field,groom=ref['groom']))
    print('Observed response',proof,flush=True)
    return trials


def study(src,source,lab,view,zone,opt=OPT):
    items=controls(src,source,lab,view,zone,opt)
    return sh.study(src,lab,view,zone,opt,items)
