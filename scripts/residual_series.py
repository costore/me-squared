"""Temperature, wetness and contrast refinement with fixed held-out tiles and bounded cumulative change."""
import time
import numpy as np
import cv2 as cv
from scipy import sparse
from .common import CP,ROOT,read,write,digest
from .feedback import WORK,load_rgb
from .regions import smooth,blur,inflate
from .transport import LUMA
from . import membrane,spatial_pbr as pbr,ray_map
from .practicals import to_linear

OPT=read(ROOT/'configs/residual-series.json')
JOURNAL=WORK/'variation.json'


def spline(points,dims,spacing):
    """Nine nonnegative tap weights of a uniform quadratic tensor-product B-spline."""
    sz=tuple(int(np.ceil(d/spacing))+3 for d in dims[::-1])
    p=np.asarray(points,'d')/spacing
    centre=np.floor(p+.5).astype('i')
    d=p-centre
    weights=np.stack([.5*(.5-d)**2,.75-d*d,.5*(.5+d)**2])
    addr=centre[:,1]*sz[1]+centre[:,0]
    idx=np.stack([addr+i+j*sz[1] for j in range(3) for i in range(3)],axis=1)
    prod=np.stack([weights[i,:,0]*weights[j,:,1] for j in range(3) for i in range(3)],axis=1)
    if idx.min()<0 or idx.max()>=np.prod(sz):
        raise ValueError('Sample outside material field')
    return sparse.csr_matrix((prod.ravel(),idx.ravel(),9*np.arange(len(points)+1,dtype='i')),
                       shape=(len(points),int(np.prod(sz)))),sz


def basis(opt):
    """Parameterize albedo by log intensity and two orthogonal spectral differences."""
    scale=np.array(membrane.settings(membrane.OPT)['units'][:3])
    R=np.eye(8)
    R[:3,:3]=np.c_[np.ones(3)*.162,np.array([1.,-1.,0.])*.121,
                     np.array([1.,1.,-2.])*.071]/scale[:,None]
    return R


def cap(previous,now,bound):
    old=np.asarray(previous)
    lo=np.minimum(-np.array(bound),old)
    hi=np.maximum(np.array(bound),old)
    return np.clip(old+now,lo,hi)-old


def information(skin,shadow,visible,hair):
    attenuation=np.array([.973,.973,.973,.67,.75,.74,.671,.613],'f')
    a=(1.-shadow[:,:,None]*attenuation)
    b=skin*visible*smooth((hair-.26)/.64)
    return a*b[:,:,None]


def split(weight,side):
    """Keep the same spatial blocks out of every normal equation of this series."""
    y,x=np.ogrid[:weight.shape[0],:weight.shape[1]]
    valid=((x//side+3*(y//side))%7==2)
    return weight*(~valid),weight*valid


def converged(rows,cfg):
    if not rows:
        return ''
    patience=cfg['patience']
    if len(rows)>=patience and all(not r['accepted'] or r['gain']<cfg['min_gain'] for r in rows[-patience:]):
        return 'plateau'
    if sum(r['wall_s'] for r in rows)>=60.*cfg['max_minutes']:
        return 'time_budget'
    if len(rows)>=len(cfg['scales']):
        return 'round_budget'
    return ''


def choose(before,after,opt):
    g=opt['guard']
    return (after['held']<before['held'] and after['dino']<before['dino']*g['dino']
              and after['face']>before['face']-g['identity'] and after['aligned']>before['aligned']-g['registered']
              and after['delta']<before['delta']+g['color'] and
                  after['landmarks']<before['landmarks']+g['landmarks'])


def dense(c,size,shape,spacing):
    """Evaluate separable spline coefficients at native screen sites."""
    def basis_matrix(length,n):
        p=np.arange(length,dtype='d')/spacing
        centre=np.floor(p+.5).astype('i')
        d=p-centre
        addr=centre[:,None]+np.arange(3)
        b=np.stack([.5*(.5-d)**2,.75-d*d,.5*(.5+d)**2],axis=1)
        return sparse.csr_matrix((b.ravel(),addr.ravel(),3*np.arange(length+1,dtype='i')),
                                  shape=(length,n))
    h,w=shape
    vertical=basis_matrix(size[1],h)
    horizontal=basis_matrix(size[0],w)
    r=c.reshape(h,w,-1)
    return np.stack([(horizontal@(vertical@r[:,:,k]).T).T.astype('f') for k in range(r.shape[-1])],axis=2)


def observations(image,source,train,px,strength):
    delta=source-image
    wide=.121*np.tanh(delta/.121)
    def filt(s):
        q=blur(wide*train[:,:,None],s*px)
        return q/np.maximum(.016,blur(train,s*px))[:,:,None]
    tone=filt(13.49)
    middle=filt(3.68)
    fine=filt(.92)
    # Broad differences have the largest ambiguity with unknown incident light.
    # Preserve a larger proportion of chromatic differences than of exposure.
    change=tone-.513*(tone@LUMA)[:,:,None]+.86*(middle-tone)+.59*(fine-middle)
    return np.clip(image+float(strength)*change,0.,1.)


def source_data(folder,view):
    from .evaluate import sample_regions
    from .regions import masks
    result=read(folder/'data.json')
    if not all(digest(folder/k)==value for k,value in result['data'].items()):
        raise ValueError('Incomplete equilibrated response')
    with np.load(folder/'support.npz') as f:
        uv,visible,fibre,coverage=(f[k] for k in ['projection','visible','fibre','regions'])
    h,w=uv.shape
    px=view['row']['face_width_px']/710.*w/view['rgb'].shape[1]
    area,shadow,regions=pbr.resized_mask(view,(w,h))
    def shrink(values):
        return cv.resize(values.astype('f'),(w,h),interpolation=cv.INTER_AREA)
    facial=sample_regions(view)
    layers=masks(view)
    oral=shrink(inflate(layers['lip'],22.9*view['row']['face_width_px']/710.))
    beard=shrink(facial['beard'])
    supported=1.-blur(oral,2.9*px)
    base=np.clip(area*coverage,0.,1.)*(1.-.58*beard)*supported
    accept=smooth((visible-.143)/.721)*smooth((uv-.153)/.701)
    occlusion=blur(fibre,1.13*px)
    allowed=blur(np.clip(base,0.,1.),3.35*px)
    mobilize=smooth((allowed-.035)/.614)
    amplitude=information(mobilize,shadow,smooth(visible),blur(fibre,1.64*px))
    weight=np.clip(base*accept*smooth((occlusion-.414)/.518),0.,1.)
    if weight.sum()<600.:
        raise pbr.DifferentialFailure('Too little exposed skin for a local held block study')
    src=shrink(view['rgb'].astype('f')/255.)
    regions.pop('lips')
    return (w,h),px,src,regions,weight,uv,amplitude,result


def score(raw,current,regions,validation,px):
    aggregate,errors=pbr.score(raw,current,regions,validation,px)
    a=(raw-current)
    light=a@LUMA
    chroma=np.average(abs(a-light[:,:,None]).mean(2),weights=validation)
    low=np.average(abs(blur(light,4.11*px)),weights=validation)
    sharp=np.average(abs(light-blur(light,1.67*px)),weights=validation)
    value=aggregate+.36*chroma+.47*low+.178*sharp
    return dict(held=value,luma=np.average(abs(light),weights=validation),
            local=aggregate,errors=errors,broad=low,detail=sharp,chroma=chroma)


def history(parent,shape):
    file=parent/'cumulative.npy'
    if not file.exists():
        return np.zeros(shape,'f')
    older=np.load(file)
    if older.shape!=shape or not np.isfinite(older).all():
        raise ValueError('Incompatible material history')
    return older


def estimate(parent,folder,view,index,opt=OPT,lab=membrane.LAB):
    """Trust-region update. The ablated material control is unchanged across all held-out tests."""
    from .generate_textures import png
    cv.setNumThreads(6)
    size,px,raw,regions,weight,uv,support,data=source_data(lab,view)
    before=load_rgb(parent/'matched.png',size)
    base=load_rgb(WORK/data['origin']/'matched.png',size)
    J=np.load(lab/'response.npy',mmap_mode='r')
    spacing,pressure=opt['scales'][index]
    spacing*=px
    train,test=split(weight,opt['block'])
    # Lips and optical shadow masks stay fixed even if an earlier solution
    # moved their intensities. Saturation is not evidence for another gain.
    valid=np.clip(train*smooth((.994-np.maximum(raw.max(2),before.max(2)))/.11),0.,1.)
    target=observations(before,raw,valid,px,pressure)
    gain=np.clip(blur(before+.058,5.11*px)/blur(base+.058,5.11*px),.77,1.213)
    system=basis(opt).astype('f')
    K=J*gain[:,:,:,None]*uv[:,:,None,None]
    dy=np.einsum('hwci,ij->hwcj',K*support[:,:,None,:],system)
    spatial=valid*.37+np.sqrt(valid)*.63
    ids=np.flatnonzero(spatial>.07)
    rng=np.random.default_rng(opt['seed']+index)
    prob=np.sqrt(spatial.ravel()[ids].astype('d'))
    use=rng.choice(ids,min(opt['active'],len(ids)),replace=False,p=prob/prob.sum())
    response,deltas,importance=pbr.statistics(before,target,dy,valid,use,px)
    coords=np.c_[use%size[0],use//size[0]]
    matrix,shape=spline(coords,size,spacing)
    count=deltas.shape[1]
    # Repeat spatial rows only for the non-redundant response statistics.
    matrix=matrix[np.repeat(np.arange(len(coords)),count)]
    weights=importance*spatial.ravel()[use,None]
    hint,analysis=pbr.estimate(matrix,shape,response.reshape(-1,8),deltas.ravel(),weights.ravel(),opt['solver'])
    controls=dense(hint,size,shape,spacing)
    physical=(controls@system.T)*support
    units=np.array(membrane.settings(membrane.OPT)['units'],'f')
    limit=np.array(opt['log_limits'],'f')
    earlier=history(parent,physical.shape)
    def change(value):
        return cap(earlier,value*physical*units,limit)/units
    def study(value):
        grid=change(value)
        pred=np.clip(before+np.einsum('hwci,hwi->hwc',K,grid),0.,1.)
        return dict(scale=value,**score(raw,pred,regions,test,px))
    trials=[study(a) for a in opt['pressures']]
    bound=score(raw,before,regions,test,px)
    trial=min(trials,key=lambda r:r['held'])
    solution=change(trial['scale'])
    total=earlier+solution*units
    np.save(folder/'cumulative.npy',total)
    np.savez_compressed(folder/'fields.npz',grid=solution,check=test,training=valid)
    png(folder/'spectral.png',.5+solution[:,:,:3]*.52)
    png(folder/'tissue.png',.5+solution[:,:,3:6]*.52)
    png(folder/'contribution.png',np.stack([valid,test,support[:,:,0]],axis=2))
    info=dict(index=index,reference=digest(parent/'matched.png'),controls=data['origin'],
             options=opt,fit=analysis,previous=bound,selected=trial,candidates=trials,
             test_count=int((test>.047).sum()),max_log_change=np.abs(total).max(axis=(0,1)))
    write(folder/'update.json',info)
    return info


def proposal(parent,folder,cfg,view,index,opt=OPT):
    """Closed-loop re-estimation of continuous regional epidermal colour, reflectance and scattering from the latest Cycles frame. Use a progressively finer spline grid only while the same held-out areas improve. Limit cumulative log change and protect highlights, lens shadows, lips and fibres."""
    folder.mkdir(exist_ok=True,parents=True)
    if not (folder/'update.json').is_file():
        estimate(parent,folder,view,index,opt)
    info=read(folder/'update.json')
    if (info['reference']!=digest(parent/'matched.png') or info['index']!=index or info['options']!=opt):
        raise ValueError('Changed parent or model parameters at a material checkpoint')
    ray_map.install(parent,folder)
    options=dict(membrane.settings(membrane.OPT),samples=opt['samples'])
    surface=pbr.apply(parent,folder,cfg,options,view)
    return dict(surface=surface,estimate=info,parameters=options)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    view=selected()[0]
    data=read(folder/'update.json')
    opt=data['options']
    with np.load(folder/'fields.npz') as f:
        test=f['check']
    size=test.shape[::-1]
    px=view['row']['face_width_px']/710.*size[0]/view['rgb'].shape[1]
    src=cv.resize(view['rgb'].astype('f')/255.,size,interpolation=cv.INTER_AREA)
    regions=pbr.resized_mask(view,size)[2]
    regions.pop('lips')
    ids=consistency(parent,folder,before,after,list(regions))
    def assess(idx,path,raw):
        s=score(src,load_rgb(path/'matched.png',size),regions,test,px)
        return dict(**s,dino=ids['dino'][idx],face=raw['identity_cosine'],
             aligned=ids['aligned'][idx],delta=raw['regions']['skin']['delta_e76'],
             landmarks=raw['render_landmarks']['mean_px'])
    old=assess(0,parent,before)
    new=assess(1,folder,after)
    valid=choose(old,new,opt)
    gain=1.-new['held']/old['held']
    return bool(valid),dict(previous=old,current=new,relative_drop=gain,**ids)


def run(opt=OPT):
    from .polish import trial
    import functools
    source=read(WORK/'membrane.json')['best']
    ledger=read(JOURNAL) if JOURNAL.exists() else dict(options=opt,initial=source,best=source,
                 history=[],started_utc=time.time(),stop_reason='',skipped=[])
    if ledger['initial']!=source or ledger['options']!=opt:
        raise ValueError('Material feedback sequence belongs to a different parent')
    if ledger['stop_reason']:
        return ledger
    if not (membrane.LAB/'data.json').is_file():
        # Unavailable for photographs without the manually traced lip curves.
        ledger['skipped'].append('No calibrated perturbations for this photograph')
        ledger['stop_reason']='no_sensitivity'
        write(JOURNAL,ledger)
        return ledger
    while not (stop:=converged(ledger['history'],opt)):
        k=len(ledger['history'])
        name='p%03d_material'%(101+k)
        parent=WORK/ledger['best']
        active=ledger.setdefault('active',dict(name=name,start=time.time()))
        if active['name']!=name:
            raise ValueError('Unexpected active material iteration')
        write(JOURNAL,ledger)
        step=functools.partial(proposal,index=k,opt=opt)
        step.__doc__=proposal.__doc__
        candidate=trial(parent,name,step,criterion,views=opt['views'])
        folder=WORK/name
        data=read(folder/'changes.json')
        accept=data['local_improved'] and candidate!=parent
        if not accept and data['accepted']:
            data.update(accepted=False,override_reason='Held-out skin or independent identity check declined')
            write(folder/'changes.json',data)
        if accept:
            ledger['best']=name
        row=dict(name=name,origin=parent.name,accepted=accept,wall_s=max(.0,time.time()-active['start']),
             gain=data['diagnostic']['relative_drop'],loss=data['result']['loss'],
             before=data['diagnostic']['previous'],after=data['diagnostic']['current'])
        ledger['history'].append(row)
        ledger.pop('active')
        write(JOURNAL,ledger)
        print('Photometric check',row['name'],round(100.*row['gain'],4),'% held-out gain. Retain',ledger['best'],flush=True)
    ledger.update(stop_reason=stop,ended_utc=time.time())
    write(JOURNAL,ledger)
    return ledger


if __name__=='__main__':
    run()
