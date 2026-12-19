"""Fit projected short beard coverage with an optical depth model, then verify it in Cycles."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import bristles
OPT=read(ROOT/'configs/shaft-density.json')
WORK=CP/'feedback'


def footprint(xy,radius,query,sigma):
    """Length quadrature of tapered, anti-aliased projected fibres. Sparse pixels by guide."""
    from scipy.sparse import coo_matrix
    from scipy.spatial import cKDTree
    if (not np.isfinite(radius).all() or np.min(radius)<=0. or radius.shape!=xy.shape[:2]
            or sigma<=0 or query.shape[-1]!=2 or xy.shape[-1]!=2):
        raise ValueError('Invalid optical support')
    sites=query.reshape(-1,2)
    grid=cKDTree(sites)
    rows=[]
    columns=[]
    values=[]
    gauss=2./(np.sqrt(2.*np.pi)*sigma)
    # Each segment integrates even when its tips fall between adjacent pixels.
    for i,(p,r) in enumerate(zip(xy,radius,strict=True)):
        arc=np.r_[0.,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
        n=max(5,int(np.ceil(arc[-1]/(.47*sigma))))
        step=arc[-1]/n
        t=step*(.5+np.arange(n))
        a=np.column_stack([np.interp(t,arc,p[:,j]) for j in range(2)])
        neighbours=np.unique([k for part in grid.query_ball_point(a,3.45*sigma) for k in part])
        if not len(neighbours):
            continue
        d=sites[neighbours,None]-a[None]
        f=np.exp(-np.sum(d**2,axis=-1)/(2.*sigma**2))
        strength=(f@np.interp(t,arc,r))*gauss*step/(np.sqrt(2.*np.pi)*sigma)
        values.extend(strength)
        rows.extend(neighbours)
        columns.extend([i]*len(neighbours))
    return coo_matrix((values,(rows,columns)),shape=(len(sites),len(xy))).tocsr()


def visible(matrix,scale):
    return -np.expm1(-matrix.dot(scale))


def fit(matrix,desired,weight,prior,ridge,opt=OPT):
    from scipy.optimize import minimize
    def objective(x):
        prediction=visible(matrix,x)
        residual=prediction-desired
        cost=np.dot(weight,residual**2)+ridge*np.sum((x-prior)**2)
        g=matrix.T@(weight*residual*(1.-prediction))+ridge*(x-prior)
        return cost,2.*g
    result=minimize(objective,prior,method='L-BFGS-B',jac=True,bounds=[(0.,opt['bound'])]*len(prior),
                    options=dict(ftol=1.e-10,maxiter=63,gtol=2.e-7))
    if not np.isfinite(result.x).all():
        raise ValueError('Unstable optical depth')
    return result.x


def assign(data,indices,w,drop,opt=OPT):
    if not np.isfinite(w).all() or w.min()<0 or w.max()>opt['bound']+.001:
        raise ValueError('Invalid fibre width')
    out=dict(data)
    out['radii']=np.array(data['radii'],copy=True)
    out['rank']=np.array(data['rank'],copy=True)
    adjusted=np.where(data['observed'][indices],np.maximum(w,opt['minimum_tracked']),w)
    out['rank'][indices]=np.where(adjusted<drop,2.,.5)
    out['radii'][indices]*=np.clip(adjusted[:,None],.414,opt['bound'])
    return out


def weights(row,p,r,observed,cam,frame,opt=OPT):
    from scipy.ndimage import gaussian_filter1d
    from .raster import sample
    px=row['scale']
    xy=cam.project(p)
    width=r*(cam.f/cam.depth(p))
    d=row['d']
    use=(d>=1.4)&(d<14.)
    grid=row['coords'][:,use,:]
    prior=sample(frame,row['coords'])
    predicted=np.clip(bristles.contrast(prior,d)[:,use]-.016,.0,.68)
    ref=np.clip(bristles.contrast(row['target'],d)[:,use]-.016,.0,.68)
    valid=(~row['held']).astype('f')
    W=valid[:,None]*np.broadcast_to(np.clip((15.-d[use])/3.,0.,1.),ref.shape)
    M=footprint(xy,width,grid,px*opt['blur_px'])*opt['screen_gain']
    y=visible(M,np.ones(len(p))).reshape(ref.shape)
    # The prior curves, skin and local backdrop are held fixed. Estimate a
    # smooth residual for unsupported rows, and resolve individual shafts only
    # in the retained parts of the photograph.
    residual=ref-predicted
    smooth=lambda a:gaussian_filter1d(a.mean(1)*valid,px*opt['profile_spacing'])
    desired=np.clip(y+residual,-.35,.73)
    position=xy.mean(1)[:,1]
    gain=np.clip(smooth(residual)/(.009+smooth(y)),-.38,.33)
    scale=1.+np.interp(position,row['y'],gain)
    w=fit(M,desired.ravel(),W.ravel(),scale,opt['ridge'],opt)
    adjusted=assign(dict(observed=observed,positions=p,radii=r,rank=np.zeros(len(r))),np.arange(len(p)),w,opt['drop'],opt)
    ratio=adjusted['radii'][:,0]/r[:,0]
    return scale,ratio-scale,dict(entries=len(p),identified=int(observed.sum()),
             intensity=np.percentile(scale,[5,50,95]),range=np.percentile(ratio,[0,20,50,80,100]),
             low_confidence=np.count_nonzero(adjusted['rank']>1.),pixels=int((W>0).sum()))


def gains(alpha,delta,step,opt=OPT):
    a,b=step
    return np.clip(1.+(alpha-1.)*a+delta*b,opt['min_slope'],opt['max_slope'])


def compute(src,lab,view,opt=OPT):
    from .coverage import read_hair
    from .camera import Camera
    from .feedback import load_rgb
    from .transport import LUMA
    from .fibre_guard import check_guides
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    p,r=read_hair(src,'beard')
    meta=read(src/'bristles.json')
    spec=read(src/'params.json')['native']['bristles']
    n=spec['record']['initial']
    data=np.load(CP/spec['record']['file'])
    sel=data['rank']<np.where(data['side']==-1,*spec['step'][:2])
    if not np.allclose(p[n:],data['positions'][sel],atol=3.e-5):
        raise ValueError('Unknown guide geometry')
    measured=data['observed'][sel]
    p,r=p[n:],r[n:]
    sides=meta['sides']
    before=check_guides(p,r,sides)
    frame=load_rgb(src/'matched.png',view['rgb'].shape[1::-1])@LUMA
    summaries=[]
    changes=[]
    start=0
    for row,count in zip(bristles.frame(view),sides,strict=True):
        ids=slice(start,start+count)
        a,b,record=weights(row,p[ids],r[ids],measured[ids],cam,frame,opt)
        summaries.append(record)
        changes.append((a,b))
        start+=count
    alpha,delta=(np.concatenate(q) for q in zip(*changes,strict=True))
    lab.mkdir(parents=True,exist_ok=True)
    path=lab/'response.npz'
    np.savez(path,alpha=alpha,delta=delta)
    info=dict(parent=src.name,sha=digest(path),path=str(path.relative_to(CP)),first=n,
             extra=len(p),sides=sides,baseline=before,evidence=summaries,prior=digest(src/'portrait.blend'))
    write(lab/'prior.json',info)
    return info


def apply_width(radii,info,step):
    path=CP/info['path']
    if digest(path)!=info['sha'] or len(radii)!=info['first']+info['extra']:
        raise ValueError('Unregistered follicle calibration')
    r=np.array(radii,copy=True)
    with np.load(path) as data:
        w=gains(data['alpha'],data['delta'],step)
    i=info['first']
    r[i:]=np.clip(radii[i:]*w[:,None],.001,.065)
    return r


def control(info):
    import bpy
    obj=next(o for o in bpy.data.objects if o.get('region')=='beard' and o.type=='CURVES')
    g=obj.data
    attr=g.attributes['radius'].data
    base=np.empty(len(attr),'f')
    attr.foreach_get('value',base)
    r=base.reshape(len(g.curves),-1)*1000.
    def set_step(step):
        result=r if step is None else apply_width(r,info,step)
        attr.foreach_set('value',np.ascontiguousarray(.001*result,'f').ravel())
        g.update_tag()
        bpy.context.view_layer.update()
        diff=abs(result-r)
        return dict(modified=np.count_nonzero(diff.max(1)>.00001),
                untouched=np.count_nonzero(diff[:info['first']]),max_change_mm=diff.max())
    return set_step


def measure(parent,lab,view,info,trials,samples,seed):
    from .optical_series import series
    from .raster import sample
    from .feedback import load_rgb
    from .transport import LUMA
    rows=[dict(fit=[],held=[]) for _ in trials]
    for row,side in zip(bristles.frame(view),['R','L'],strict=True):
        xy=row['coords'].reshape(-1,2)
        rect=np.r_[np.floor(xy.min(0))-8,np.ceil(xy.max(0))+8].astype(int).tolist()
        src=series(parent,lab/side,view,'shaft_density',info,trials,rect,seed,samples)
        for i,item in enumerate(rows):
            y=load_rgb(src/f'{i:03d}.png',view['rgb'].shape[1::-1])@LUMA
            pred=sample(y,row['coords'])
            for key,group in [('held',row['held']),('fit',~row['held'])]:
                item[key].append(bristles.score(row['target'],pred,row['d'],group))
            print('Measured',side,i,*[round(item[k][-1][name],5) for k in ('fit','held')
                          for name in ('loss','mass','texture','patch')],flush=True)
    write(lab/'scores.json',rows)
    return rows


def capture(src,lab,view,opt=OPT):
    if not (lab/'prior.json').is_file():
        compute(src,lab,view,opt)
    info=read(lab/'prior.json')
    if info['prior']!=digest(src/'portrait.blend'):
        raise ValueError('Wrong calibration source')
    return measure(src,lab/'exposure',view,info,opt['dose'],opt['samples'],opt['seed'])


def combined(row):
    return sum(x['loss'] for x in row)


def improved(base,obs,key,opt=OPT):
    gate=opt['limits']
    return (len(base)==len(obs)==2 and combined(obs)<combined(base)*gate[key]
           and all(n['loss']<a['loss']*gate['side'] and n['patch']<a['patch']*gate['patch']
                   for a,n in zip(base,obs)))


def pick(rows):
    allowed=[i for i,row in enumerate(rows) if i and improved(rows[0]['fit'],row['fit'],'fit')]
    return min(allowed,key=lambda i:combined(rows[i]['fit']),default=0)


class WeakResponse(ValueError):
    pass


def proposal(parent,folder,cfg,view):
    """Refine only the new cheek follicle diameters with subpixel path quadrature. Keep their roots and count identical. Test all gains and confirm independently under the current lighting."""
    from .lash_fit import revise
    from .fibre_guard import check_guides
    src=WORK/read(WORK/'fibre_guard.json')['best']
    lab=folder/'coverage'
    rows=capture(src,lab,view)
    i=pick(rows)
    if not i or not improved(rows[0]['held'],rows[i]['held'],'held'):
        raise WeakResponse('The new shaft widths did not improve both sets')
    info=read(lab/'prior.json')
    step=OPT['dose'][i]
    check=measure(parent,lab/'proof',view,info,[None,step],OPT['repeat_samples'],OPT['repeat_seed'])
    if not all(improved(check[0][k],check[1][k],k) for k in ('fit','held')):
        raise WeakResponse('The new cheek width failed the light-transfer test')
    def shift(key,p,r):
        if key!='beard':
            return p,r,None
        widths=apply_width(r,info,step)
        mask=slice(info['first'],None)
        stats=check_guides(p[mask],widths[mask],info['sides'])
        return p,widths,stats
    summary=revise(parent,folder,cfg,shift)
    cfg['native']=dict(diameter=dict(info=info,step=step))
    return dict(settings=OPT,choice=i,trial=digest(lab/'exposure/scores.json'),
                proof=digest(lab/'proof/scores.json'),groom=summary,estimated=info['evidence'])


def install(folder,spec):
    note=control(spec['info'])(spec['step'])
    if note['untouched'] or note['modified']>spec['info']['extra']:
        raise ValueError('Unexpected changes to old shafts')
    write(folder/'diameters.json',note)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .raster import sample
    from .transport import LUMA
    from .fibre_guard import audit,support
    from .complexion import consistency
    from .coverage import read_hair
    view=selected()[0]
    patterns=bristles.frame(view)
    def quality(file):
        y=load_rgb(file/'matched.png',view['rgb'].shape[1::-1])@LUMA
        rows=dict(fit=[],held=[])
        for row in patterns:
            q=sample(y,row['coords'])
            for key,test in [('fit',~row['held']),('held',row['held'])]:
                rows[key].append(bristles.score(row['target'],q,row['d'],test))
        return rows
    p,r=read_hair(parent,'beard')
    q,w=read_hair(folder,'beard')
    first=read(folder/'coverage/prior.json')['first']
    if not (np.array_equal(p,q) and np.array_equal(w[:first],r[:first])):
        raise ValueError('Edited more than the new radii')
    a,b=quality(parent),quality(folder)
    drift=audit(parent,folder/'matched.png',view,support(view)[0])
    feat=consistency(parent,folder,before,after,['head','skin','beard'])
    gate=OPT['limits']
    ok=bool(all(improved(a[k],b[k],k) for k in ('fit','held'))
            and not drift['fault']
            and feat['regional'][1,0]<feat['regional'][0,0]*gate['head']
            and feat['dino'][1]<feat['dino'][0]*gate['dino']
            and feat['aligned'][1]>feat['aligned'][0]-gate['identity']
            and feat['delta_e'][1,1]<feat['delta_e'][0,1]+gate['color'])
    return ok,dict(before=a,after=b,drift=drift,geometry=read(folder/'diameters.json'),**feat)


def main():
    from .revision import search
    src=WORK/read(WORK/'fibre_guard.json')['best']
    ready=(src/'bristles.json').is_file()
    search('direct_balance','shaft_density','p154_gauge',proposal,criterion,
        'front face bare_face left45 right45 left90 right90',
        '' if ready else 'No verified additional follicles',errors=(WeakResponse,))


if __name__=='__main__':
    main()
