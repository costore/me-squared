"""Fit curves to the spatial movement of real Cycles highlights with the roots locked."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import pale_fibres as pf,shaft_sheen as sh,goatee as g

OPT=dict(pf.OPT,**read(ROOT/'configs/whisker-paths.json'))


def transport(partition,bright,xy,targets):
    """Bilinearly splat the measured change for each proposed 3D path into a sparse bank."""
    from scipy.sparse import coo_matrix
    h,w=bright.shape
    n,k,t,_=targets.shape
    if (xy.shape!=(n,t,2) or partition.shape!=(h*w,n) or t<2):
        raise ValueError('Unregistered scattering response')
    v=partition.tocoo()
    power=bright.ravel()[v.row]*v.data
    good=power>1.e-5
    power=power[good]
    ids=v.col[good]
    if not len(ids):
        raise ValueError('Unmeasured guide response')
    point=np.column_stack((v.row[good]%w,v.row[good]//w))
    a=xy[ids,:-1]
    d=xy[ids,1:]-a
    u=np.clip(((point[:,None]-a)*d).sum(-1)/np.maximum(.00001,(d*d).sum(-1)),0.,1.)
    closest=((point[:,None]-a-u[...,None]*d)**2).sum(-1).argmin(1)
    s=u[np.arange(len(u)),closest]
    delta=targets-xy[:,None]
    q=(point[:,None]+delta[ids,:,closest,:]*(1-s[:,None,None])+
                          delta[ids,:,closest+1,:]*s[:,None,None])
    row=np.broadcast_to(ids[:,None]*k+np.arange(k),q.shape[:2])
    x,y=q.transpose(2,0,1)
    a,b=np.floor(x).astype(int),np.floor(y).astype(int)
    cols,rows,data=[],[],[]
    for dx in (0,1):
        for dy in (0,1):
            j,l=a+dx,b+dy
            values=(1.-abs(x-j))*(1.-abs(y-l))*power[:,None]
            ok=(j>=0)&(l>=0)&(j<w)&(l<h)&(values>1.e-6)
            rows.append(row[ok])
            cols.append((l*w+j)[ok])
            data.append(values[ok])
    bank=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),
                      shape=(n*k,h*w))
    return bank.tocsr()


def solve(paths,target,weight,cost,opt=OPT):
    """One optical weight and one trajectory per root, jointly penalising departure from rest."""
    k=len(cost)
    if (not k or paths.shape[0]%k or target.shape!=weight.shape or weight.sum()<48.
            or paths.shape[1]!=len(weight) or cost[0]!=0. or min(cost)<0.
            or not np.isfinite(weight).all() or weight.min()<0.):
        raise ValueError('Wrong bundle or unsupported measurement')
    n=paths.shape[0]//k
    active=np.unique(paths.indices)
    cells=paths[:,active].tocsr()
    power=(cells.multiply(cells)@weight[active]).reshape(n,k)
    reg=opt['lambda']+opt['mass']*power[:,0]
    prior=opt['prior']
    residual=target[active].copy()
    w=weight[active]
    if w.sum()<4. or power.max()<.001:
        raise ValueError('No scattering in calibration region')
    def loss():
        return float(np.average(abs(residual),weights=w))
    start=loss()
    rng=np.random.default_rng(opt['order'])
    idx=np.zeros(n,int)
    levels=np.zeros(n)
    sparse=[]
    for i in range(n):
        u=cells[i*k:(i+1)*k]
        local=np.unique(u.indices)
        sparse.append((local,u[:,local].toarray()))
    for _ in range(opt['steps']):
        for i in rng.permutation(n):
            local,F=sparse[i]
            y=residual[local]+F[idx[i]]*levels[i]
            rhs=F@(w[local]*y)+reg[i]*prior
            norm=power[i]+reg[i]
            gain=np.clip(rhs/norm,0.,1.)
            objective=gain*(gain*norm-2*rhs)
            objective+=opt['penalty']*np.asarray(cost)*(reg[i]+power[i,0])
            j=objective.argmin()
            levels[i]=gain[j]
            idx[i]=j
            residual[local]=y-F[j]*levels[i]
    return idx,levels,dict(before=start,after=loss(),moved=int((idx!=0).sum()),
                           responsive=int((power[:,0]>opt['lambda']).sum()))


def invert(src,lab,view,zone,opt=OPT):
    from .transport import LUMA
    from .feedback import load_rgb
    from .camera import Camera
    from .anchor import Contact
    from .regions import blur
    from .optical_series import check
    (a,b,c,d),w,h,px=sh.region(view,zone,opt)
    docs=read(lab/'screen/plan.json')
    plate=read(lab/'screen/series.json')
    if not check(lab/'screen',plate) or docs['model']!=digest(src/'portrait.blend') or docs['zone']!=zone:
        raise ValueError('Different registrations or sampling backends')
    selected=next(i for i,t in enumerate(docs['trials']) if t['params']==opt['parameters'])
    base,flash=[docs['trials'][i] for i in [0,selected]]
    if (base['groom']['sha']!=digest(CP/base['groom']['file']) or base['field']!=flash['field']
           or digest(CP/base['field']['file'])!=base['field']['sha'] or any(base['params'][:2])
           or flash['groom']['sha']!=base['groom']['sha']):
        raise ValueError('Groom changed in the calibration paths')
    field=np.load(CP/flash['field']['file'])
    with np.load(CP/base['groom']['file']) as z:
        p,r,tones=z['p'],z['r'],z['c']
    photo=view['rgb'][b:d,a:c].astype('f')/255.@LUMA
    ref,probe=[load_rgb(lab/'screen'/f'{i:03d}.png')[b:d,a:c]@LUMA for i in [0,selected]]
    model=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    project=lambda t:model.project(t)-.5-[a,b]
    xy=project(p)
    ids,B=pf.partition(xy,field,w.shape,px,opt)
    surface=Contact.surface(CP/read(src/'params.json')['material']['bake_dir'])
    guides=p[ids].astype('d')
    normals=surface.distance(guides[:,0])[1]
    variants=[]
    prior=[]
    for span in opt['spans']:
        for delta in opt['rotations']:
            v=g.steer(guides,normals,np.full(len(ids),delta),np.full(len(ids),span))
            offset=v-guides
            shrink=opt['upper_mm']/np.maximum(.001,np.linalg.norm(offset,axis=2).max(1))
            variants.append(guides+offset*np.minimum(1.,shrink[:,None,None]))
            prior.append((delta/.38)**2+((span-1.)/.34)**2)
    positions=np.stack(variants,1)
    observed=np.maximum(0.,probe-ref-.003)
    A=transport(B,observed,xy[ids],project(positions))
    train=w*(~h)
    residual=photo-ref
    coarse=g.lowpass(residual,train,opt['blur']*px)
    target=residual-.74*coarse
    index,strength,report=solve(A,target.ravel(),train.ravel(),prior,opt)
    fit=positions[np.arange(len(ids)),index]
    return dict(p=p,r=r,c=tones,surface=surface,ids=ids,field=field,
                suggested=fit,trace=dict(controls=index,levels=strength,analysis=report,
                                         ids=ids,sha=digest(lab/'screen/series.json')))


def prepare(src,lab,view,zone,opt=OPT):
    from .facial_fibres import store
    result=invert(src,lab,view,zone,opt)
    job=lab/'paths'
    write(job/'fit.json',dict(result['trace'],settings=opt,zone=zone))
    print(zone,result['trace']['analysis'],flush=True)
    choices=[]
    p=result['p']
    ix=result['ids']
    active=result['field']
    shift=result['suggested']-p[ix]
    lens=result['trace']['levels']
    changed={}
    for i,(move,gain) in enumerate(opt['recipes']):
        field=pf.propose(active,ix,lens**opt['gamma'],gain)
        filename=job/f'weight{i:02d}.npy'
        if not filename.is_file():
            np.save(filename,field)
        if not np.array_equal(np.load(filename),field):
            raise ValueError('Wrong strand weights')
        mask=dict(file=filename.relative_to(CP).as_posix(),sha=digest(filename),active=int((field>0).sum()))
        if move not in changed:
            q=p.copy()
            report=dict(moved=0)
            if move:
                proposal=(p[ix]+shift*move).astype('f')
                moving=np.flatnonzero((np.linalg.norm(shift,axis=-1).max(-1)>.001)&(lens>.034))
                ids=ix[moving]
                q[ids],report=g.guard(p[ids],proposal[moving],result['surface'])
            changed[move]=store(job/'guides',i,'beard',q,result['r'],result['c'],p[:,0],
                                dict(controls=[move],contact=report))
        choices.append(dict(params=opt['parameters'] if gain else sh.OPT['trials'][0],
                         field=mask,groom=changed[move]))
    return choices


def study(src,lab,view,zone,opt=OPT):
    trials=prepare(src,lab,view,zone,opt)
    return sh.study(src,lab/'paths',view,zone,opt,trials)
