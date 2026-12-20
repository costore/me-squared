"""Photometric calibration of isolated pale chin hairs using the real projected curve geometry."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import shaft_sheen as sh

OPT=read(ROOT/'configs/chin-scatter.json')


def basis(xy,diameter,shape,sigma=.68,padding=2):
    """Map a strand to its visible profile. Preserve length and projected diameter in pixel units."""
    from scipy.sparse import csc_matrix
    from .strand_bundle import quadrature
    h,w=shape
    if (xy.shape!=(*diameter.shape,2) or min(shape)<1 or sigma<=0. or padding<1
         or not np.isfinite(xy).all() or not (diameter>0.).all()):
        raise ValueError('Invalid projected shafts')
    ids,q=quadrature(xy,diameter)
    grid=np.arange(-padding,padding+1)
    u,v=[p.ravel() for p in np.meshgrid(grid,grid)]
    batches=[]
    for i in range(0,len(q),8192):
        x,y,m,_=q[i:i+8192].T
        ix=np.rint(x).astype(int)[:,None]+u[None]
        iy=np.rint(y).astype(int)[:,None]+v[None]
        K=np.exp(-.5*((ix-x[:,None])**2+(iy-y[:,None])**2)/sigma**2)
        values=m[:,None]*K/K.sum(1,keepdims=True)
        valid=(ix>=0)&(ix<w)&(iy>=0)&(iy<h)&(values>1.e-12)
        batches.append(((iy*w+ix)[valid],np.broadcast_to(ids[i:i+8192,None],iy.shape)[valid],values[valid]))
    a,b,v=[np.concatenate(items) for items in zip(*batches)]
    return csc_matrix((v,(a,b)),shape=(h*w,len(xy)))


def pack(A,merit,groups,limit):
    """Greedy sparse coding. Strands sharing any bright-response sample require separate frames."""
    if groups<1 or limit<1 or merit.shape!=(A.shape[1],) or not np.isfinite(merit).all():
        raise ValueError('Invalid coding scheme')
    rows=[[] for _ in range(groups)]
    used=np.zeros((groups,A.shape[0]),bool)
    m=A.tocsc()
    for j in np.argsort(-merit,kind='stable'):
        idx=m.indices[m.indptr[j]:m.indptr[j+1]]
        if merit[j]<=0 or not idx.size:
            continue
        for k in sorted(range(groups),key=lambda k:len(rows[k])):
            if len(rows[k])<limit and not used[k,idx].any():
                rows[k].append(int(j))
                used[k,idx]=True
                break
    return [row for row in rows if row]


def isolate(A,groups,changes,excess=0.):
    """Extract observed intensity gains only within each strand's disjoint optical support."""
    m=A.tocsc()
    if len(groups)!=len(changes) or not groups or excess<0.:
        raise ValueError('Unpaired differential images')
    occupied=set()
    result=m.copy()
    result.data.fill(0.)
    for row,raw in zip(groups,changes,strict=True):
        if (any(j in occupied or not 0<=j<m.shape[1] for j in row)
              or m[:,row].getnnz(axis=1).max()>1 or not np.isfinite(raw).all() or raw.size!=A.shape[0]):
            raise ValueError('Ambiguous strand or input frame')
        occupied.update(row)
        for j in row:
            sl=slice(m.indptr[j],m.indptr[j+1])
            idx=m.indices[sl]
            result.data[sl]=np.maximum(0.,raw.ravel()[idx]-excess)
    result.eliminate_zeros()
    return result


def residual(goal,current,w,px):
    from .goatee import lowpass
    def fine(im,sigma):
        return im-lowpass(im,w,sigma*px)
    a,b=[np.maximum(0.,fine(im,1.48)-.027) for im in (goal,current)]
    return ((goal-current-.72*lowpass(goal-current,w,3.1*px))*.58+.66*(a-b))*(w>0.)


def solve(A,target,w,penalty):
    """Fit only the measured guides, preserving an upper bound on their energy."""
    from scipy.optimize import minimize
    if (target.shape!=w.shape or A.shape[0]!=w.size or not np.isfinite(A.data).all()
          or not np.isfinite(target).all() or not np.all((w>=0)&(w<=1)) or penalty<0.):
        raise ValueError('Unusable shaft attenuation')
    scale=w.ravel()
    y=target.ravel()
    cols=np.flatnonzero(np.asarray(A.power(2).T@scale).ravel()>1.e-8)
    if not len(cols):
        raise ValueError('No observed chin shafts')
    mat=A[:,cols]
    def fn(x):
        e=(mat@x-y)
        r=scale*e
        return .5*(e@r+penalty*(x@x)),mat.T@r+penalty*x
    initial=np.zeros(len(cols))
    fit=minimize(fn,initial,jac=True,method='L-BFGS-B',bounds=[(0.,1.)]*len(cols),
           options={'maxiter':320,'ftol':1.e-13,'gtol':1.e-8})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError('Guide response unresolved')
    x=np.zeros(A.shape[1])
    x[cols]=fit.x
    return x,dict(before=float(fn(initial)[0]),after=float(fit.fun),samples=len(cols))


def extend(base,ids,gains,factor):
    if (not np.all((ids>=0)&(ids<len(base))) or len(set(ids))!=len(ids)
           or not np.all((base>=0.)&(base<=1.)) or np.any(base[ids]>0.)
           or gains.shape!=ids.shape or not np.all((gains>=0.)&(gains<=1.))
           or not 0.<=factor<=3.):
        raise ValueError('Invalid guide selection or overlapping whisker population')
    out=base.copy()
    out[ids]=np.minimum(1.,gains*factor)
    return out


class Weak(ValueError):
    pass


def field(src):
    cfg=read(src/'params.json')
    candidates=[v['secondary_fibres']['trial'] for v in cfg.get('inherited',[])+[cfg.get('native',{})]
                if 'secondary_fibres' in v]
    if not candidates:
        raise Weak('No calibrated light shaft material')
    if len(candidates)!=1:
        raise ValueError('Conflicting active beard scatterers')
    record=candidates[0]
    source=CP/record['field']['file']
    if digest(source)!=record['field']['sha']:
        raise ValueError('Changed source shaft weights')
    return np.ascontiguousarray(record['params'][1]*np.load(source),'f')


def prepare(src,view,opt=OPT):
    from .whorl_fit import data
    from .camera import Camera
    from .feedback import load_rgb
    from .anchor import Contact
    from .regions import smooth
    from .transport import LUMA
    from .sub_labial import origin
    (a,b,c,d),w,h,px=sh.region(view,'chin')
    p,r,melanin=data(src)
    saved=field(src)
    pose=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    center,scale=origin(view)
    xy=pose.project(p)-.5
    visible=sh.domain((xy-center)/scale,'chin').mean(axis=1)
    ids=np.flatnonzero((saved==0)&(visible>.13)&(p[:,0,2]>86.))
    if len(ids)<50:
        raise Weak('Missing visible dark beard population')
    local=xy[ids]-[a,b]
    model=CP/read(src/'params.json')['material']['bake_dir']
    clearance,_=Contact.surface(model).distance(p[ids])
    diam=r[ids]*2.*pose.f/pose.depth(p[ids])
    # Remove the influence of embedded portions while preserving finite arc quadrature.
    exposed=smooth((clearance+r[ids])/(2.*r[ids]))
    detector=opt['detector']
    A=basis(local,diam*np.maximum(.0001,exposed),w.shape,detector['sigma_px']*px,detector['padding_px'])
    goal=view['rgb'][b:d,a:c].astype('d')/255.@LUMA
    ref=load_rgb(src/'matched.png')[b:d,a:c]@LUMA
    valid=w*(~h)
    target=residual(goal,ref,valid,px)
    mass=A.T@valid.ravel()
    corr=(A.T@(valid*target).ravel())/np.maximum(.01,np.sqrt(mass))
    corr*=.82+.18*np.sqrt(melanin[ids])
    corr[(mass<detector['min_mass'])|(corr<detector['min_strength'])]=0.
    groups=pack(A,corr,detector['groups'],detector['per_group'])
    if not groups:
        raise Weak('No well-supported positive highlights')
    return dict(goal=goal,A=A,ids=ids,base=saved,groups=groups,area=(a,b,c,d),
                support=valid,held=h,px=px,clearance=clearance)


def save_w(path,values,run):
    if values.ndim!=1 or values.dtype!=np.float32 or not ((values>=0.)&(values<=1.)).all():
        raise ValueError('Invalid input to physical hair material')
    if run and not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.with_suffix('.tmp').open('wb') as f:
            np.save(f,values)
        path.with_suffix('.tmp').replace(path)
    if not path.is_file():
        raise ValueError('Missing beard-control record')
    data=np.load(path)
    if data.dtype!=values.dtype or not np.array_equal(data,values):
        raise ValueError('Prior computation disagrees with the measured per-strand pigment')
    return dict(file=path.relative_to(CP).as_posix(),sha=digest(path))


def capture(src,lab,view,initial,trials,stage,opt=OPT,run=True):
    from .runtime import blender
    from .pigment_delta import resized
    from .waterline import border
    from .production_batches import on
    from .optical_series import check
    cfg=opt[stage]
    original=list(view['rgb'].shape[1::-1])
    edge=cfg.get('edge',max(original))
    resolution=[round(n*edge/max(original)) for n in original]
    rect=sh.region(view,'chin')[0]
    box=resized(rect,original,resolution)
    model=src/'portrait.blend'
    spec=dict(resolution=resolution,original=original,model=digest(model),
           initial=initial,trials=trials,zone='chin',rect=rect,box=box,
           method=digest(ROOT/'scripts/probe_chin_scatter.py'),border=border(box,resolution),
           samples=cfg['samples'],seed=cfg['seed'])
    place=lab/stage
    doc=place/'plan.json'
    if run and not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Lighting or mask parameters changed')
    proof=place/'series.json'
    if run and not proof.exists():
        with on('CPU'):
            blender('Chin scattering '+stage,'probe_chin_scatter','study',place,
                    file=model,log=place/'cycles.log')
    rows=read(proof)
    if not check(place,rows):
        raise ValueError('Inconsistent camera or backend')
    for trial,row in zip(trials,rows,strict=True):
        info=row['geometry']
        if (info['settings']!=trial['params'] or info['influence']!=trial['weights']['sha']
             or info['updated']!=trial['active'] or info['n']!=rows[0]['geometry']['n']
             or info['existing']!=rows[0]['geometry']['existing']):
            raise ValueError('Applied pigment not confirmed')
    return place


def trial(lab,tag,params,base,weights,run):
    return dict(params=params,active=int(np.sum(weights!=base)),
                weights=save_w(lab/'weights'/(tag+'.npy'),weights,run))


def calibrate(src,lab,view,opt=OPT,run=True):
    ctx=prepare(src,view,opt)
    base=ctx['base']
    initial=save_w(lab/'weights/base.npy',base,run)
    rows=[]
    amp=opt['detector']['probe']
    for i,row in enumerate([[]]+ctx['groups']):
        values=extend(base,ctx['ids'][row],np.full(len(row),amp),1.)
        rows.append(trial(lab,f'probe-{i:02d}',[i],base,values,run))
    place=capture(src,lab,view,initial,rows,'probe',opt,run)
    return ctx,initial,place


def select(scores):
    rows=scores['screen']
    i=sh.choose(rows)
    if not i:
        return 0,False
    if set(scores)!={'screen','verification','large'} or any(
             len(scores[key])!=2 for key in ('verification','large')):
        raise ValueError('Both independent seed and higher scale required')
    return i,bool(sh.better(rows[0],rows[i]) and sh.better(*scores['verification'])
                       and sh.better(*scores['large']))


def observed(ctx,place,detector):
    from .feedback import load_rgb
    from .transport import LUMA
    a,b,c,d=ctx['area']
    def value(i):
        return load_rgb(place/f'{i:03d}.png')[b:d,a:c]@LUMA
    base=value(0)
    delta=[value(i+1)-base for i in range(len(ctx['groups']))]
    M=isolate(ctx['A'],ctx['groups'],delta,detector['excess'])
    target=residual(ctx['goal'],base,ctx['support'],ctx['px'])
    x,cost=solve(M,target,ctx['support'],detector['regularization'])
    x[x<detector['threshold']]=0.
    cost.update(num_groups=len(delta),domain=len(ctx['ids']),observed=sum(map(len,ctx['groups'])),
                positive=int((x>0).sum()),pairs=int(M.nnz))
    return x*detector['probe'],cost


def study(src,lab,view,opt=OPT,run=True):
    ctx,init,probe=calibrate(src,lab,view,opt,run)
    gains,cost=observed(ctx,probe,opt['detector'])
    if run:
        print('Observed light shafts',cost,flush=True)
    rows=[]
    base=ctx['base']
    for i,level in enumerate(opt['profiles']):
        weights=extend(base,ctx['ids'],gains,level)
        rows.append(trial(lab,f'candidate-{i:02d}',[level],base,weights,run))
    def proof(folder):
        return dict(series=digest(folder/'series.json'),plan=digest(folder/'plan.json'))
    proofs=dict(probe=proof(probe))
    scores={}
    def frame(key,trials):
        place=capture(src,lab,view,init,trials,key,opt,run)
        proofs[key]=proof(place)
        scores[key]=sh.measure(view,place)
        if run:
            print(key,[[round(q[v]['loss'],6) for v in ('fit','held')] for q in scores[key]],flush=True)
    frame('screen',rows)
    i=sh.choose(scores['screen'])
    if i:
        for check in ('verification','large'):
            frame(check,[rows[0],rows[i]])
    index,ok=select(scores)
    info=dict(source=digest(src/'portrait.blend'),choice=index,initial=init,control=rows[index],
               qualified=ok,proofs=proofs,observed=cost,scores=scores)
    doc=lab/'decision.json'
    if run and not doc.is_file():
        write(doc,info)
    if read(doc)!=info:
        raise ValueError('Inconsistent replay of the comparison')
    return info


def spec(lab,info):
    return dict(chosen=info['control'],initial=info['initial'],measurements=digest(lab/'decision.json'))


def proposal(parent,folder,cfg,view):
    """Measure individual beard fibres using disjoint differential Cycles renderings. Fit pale shaft scattering without changing the groom. Require reproducible benefit on unseen pixels and two image scales."""
    lab=folder/'bench'
    info=study(parent,lab,view,run=not (lab/'decision.json').exists())
    if not info['choice'] or not info['control']['active']:
        raise Weak('No fitting-set improvement in isolated pale chin hairs')
    edit=spec(lab,info)
    cfg['native']=dict(chin_scatter=edit)
    return dict(edit=edit,screened=info['qualified'],active=info['control']['active'],
                positive=info['observed']['positive'])


def criterion(parent,folder,before,after):
    from .transport import LUMA
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .root_pigment import global_guard
    view=selected()[0]
    (a,b,c,d),w,h,px=sh.region(view,'chin')
    target=view['rgb'][b:d,a:c].astype('f')/255.@LUMA
    frames=[sh.score(target,load_rgb(src/'matched.png')[b:d,a:c]@LUMA,w,h,px)
            for src in (parent,folder)]
    info=read(folder/'bench/decision.json')
    safe=global_guard(before,after)
    local=sh.better(*frames)
    return bool(local and info['qualified'] and safe),dict(frames=frames,face=safe,
                   qualified=info['qualified'],local=local)


def audit(parent,folder):
    from .analyze_photos import selected
    from .whorl_fit import data
    lab=folder/'bench'
    result=study(parent,lab,selected()[0],run=False)
    expected=spec(lab,result)
    proof=read(folder/'prepared.json')['statistics']
    cfg=read(folder/'params.json')['native']['chin_scatter']
    updates=read(folder/'changes.json')['updates']
    initial=np.load(CP/result['initial']['file'])
    control=result['control']
    if (cfg!=expected or updates!=dict(edit=expected,screened=result['qualified'],
            active=control['active'],positive=result['observed']['positive'])
            or proof['influence']!=control['weights']['sha'] or proof['settings']!=control['params']
            or proof['updated']!=control['active'] or proof['n']!=len(initial)
            or proof['existing']!=np.count_nonzero(initial)
            or not all(np.array_equal(x,y) for x,y in zip(data(parent),data(folder),strict=True))):
        raise ValueError('Discrepancy between the measured and installed chin scattering')
    return dict(changed=control['active'],qualified=result['qualified'],
                held=[q['held']['loss'] for q in result['scores']['large']])


def stage():
    from .native_selection import build
    return build('tuft_tone','chin_scatter',227,'scatter',
             'probe_relay optical_series shaft_sheen root_pigment sub_labial whorl_fit '
             'goatee strand_bundle coverage raster anchor camera pigment_delta',
             ['shaft-sheen','root-pigment','sub-labial','goatee','anchor','chin-scatter'],
             criterion,audit)


def main():
    from .native_pass import perform
    return perform('tuft_tone','chin_scatter','p227_scatter',proposal,criterion,
                   'front face left45 right45 left90 right90 eye',Weak)


if __name__=='__main__':
    main()
