"""Follow a failed colour/diameter bracket with calibrated bright and dark local contrast."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import brow_scatter as bs

WORK=CP/'feedback'
OPT=read(ROOT/'configs/brow-power.json')


def usable(rows):
    ids=[i for i,x in enumerate(rows) if x[2]==0 and max(x[:2])>0.]
    if np.linalg.matrix_rank(np.asarray(rows)[ids,:2])!=2:
        raise ValueError('Width and tint calibration must be independent')
    return ids


def correction(coefs,responses,measurements,w,opt=OPT):
    # Use only exposures with unchanged BSDF. Radius and pigment predictions
    # come from orthogonal measurements; the gains are fitted jointly in RGB luma.
    if not w.sum()>2. or np.min(w)<0. or not np.isfinite(measurements).all():
        raise ValueError('Insufficient spectral support')
    screen=coefs[:,:,None,None]*responses
    x=screen.reshape(len(coefs),2,-1).transpose(0,2,1).reshape(-1,2).astype('d')
    y=measurements.ravel()
    weight=np.broadcast_to(w,measurements.shape).ravel()
    a=x.T*weight
    lhs=a@x
    if np.linalg.matrix_rank(lhs)<2:
        raise ValueError('Unstable paired softbox gain')
    sol=np.linalg.solve(lhs,a@y)
    return np.clip(sol,*opt['trust'])


def penalty(J,base,ref,weight,px,opt=OPT):
    import cv2 as cv
    w=weight.astype('d')
    a,b=base.astype('d'),ref.astype('d')
    n=J.shape[1]//2
    reg=np.repeat(opt['prior'],n)
    mass=w.sum()
    def smoother(r):
        def conv(x):
            return cv.GaussianBlur(x,(0,0),px*r,borderType=cv.BORDER_CONSTANT)
        unit=np.maximum(1.e-5,conv(w))
        return lambda x:conv(w*x)/unit,lambda y:w*conv(y/unit)
    filt,back=smoother(opt['radius'])
    low,broad=smoother(opt['mean_scale'])
    d=b-filt(b)
    threshold=opt['step_threshold']
    powers=[(-1.,opt['shadow']),(1.,opt['spark'])]
    def norm(y):
        return np.sqrt((w*y*y).sum()+1.e-9)
    def kernel(y):
        z=np.hypot(y,opt['knee'])
        return opt['knee']*np.sum(w*(z-opt['knee'])),w*y*opt['knee']/z
    def evaluate(x):
        image=a+(J@x).reshape(w.shape)
        e=image-b
        carrier=image-filt(image)
        err=carrier-d
        z=(w*e).sum()/mass
        val=opt['bias']*z*z*mass*.5+.5*np.dot(reg*x,x)
        grad=opt['bias']*z*w
        intensity,g=kernel(e)
        val+=opt['luma']*intensity
        grad+=opt['luma']*g
        shade,h=kernel(low(e))
        val+=opt['local']*shade
        grad+=opt['local']*broad(h)
        detail,g=kernel(err)
        val+=opt['detail']*detail
        g*=opt['detail']
        for sign,strength in powers:
            y=np.maximum(0.,sign*carrier-threshold)
            target=np.maximum(0.,sign*d-threshold)
            n=norm(y)
            delta=n-norm(target)
            g+=strength*sign*delta*w*y/n
            val+=strength*delta*delta*.5
        grad+=g-back(g)
        return val,J.T@grad.ravel()+reg*x
    return evaluate


def guard(a,b,opt=OPT):
    return bs.guarded(a,b) and all(b[k]['power']<=a[k]['power']*opt['max_growth']
                                     for k in ['fit','held'])


def choice(rows,opt=OPT):
    values=[dict(fit=v['fit'],held=v['fit']) for v in rows]
    keep=[i for i,r in enumerate(values) if guard(values[0],r,opt)]
    return min(keep,key=lambda i:values[i]['fit']['cost'],default=0)


def calibration(src):
    key=digest(src/'portrait.blend')
    folder=WORK/'rejected/p163_brow_film'
    local=WORK/'p163_brow_film/measured'
    archives=[v/'measured' for v in sorted(folder.glob('[0-9]*'),key=lambda f:int(f.name),reverse=True) if v.is_dir()]
    for path in [local,*archives]:
        if ((path/'selection.json').is_file() and read(path/'exposure.json')['source']==key
            and read(path/'exposure.json')['settings']==bs.OPT):
            return path
    raise bs.Unknown('No previous joint brow measurement for this model')


def estimate(src,lab,view,opt=OPT):
    import shutil
    from scipy import sparse
    from scipy.optimize import minimize
    from .optical_series import check
    from .feedback import load_rgb
    from .transport import LUMA
    from .regions import smooth
    from .coded_fibres import training_layout
    path=calibration(src)
    meta=read(path/'exposure.json')
    last=read(path/'selection.json')
    if not last['response']['valid']:
        raise bs.Unknown('No independent evidence for width and shade')
    def series(name,expected):
        file=path/name
        if (file/'cpu/series.json').is_file():
            file=file/'cpu'
        if (digest(file/'series.json')!=expected or not check(file,read(file/'series.json'))
            or read(file/'plan.json')['model']!=meta['source']):
            raise ValueError('Corrupt brow calibration')
        return file
    chart=series('check',last['series'])
    shot=path/'controls'
    if (shot/'cpu/series.json').is_file():
        shot=shot/'cpu'
    if (digest(shot/'plan.json')!=last['response']['measurement']['plan'] or
        read(shot/'plan.json')['model']!=meta['source'] or not check(shot,read(shot/'series.json')) or
        digest(path/'memory.npz')!=meta['memory'] or digest(path/'support.npz')!=meta['support']):
        raise ValueError('Unverified brow responses')
    lab.mkdir(exist_ok=True,parents=True)
    for name in ['memory.npz','support.npz','exposure.json']:
        shutil.copyfile(path/name,lab/name)
    with np.load(lab/'memory.npz') as z:
        data=dict(z)
    px=float(data['px'])
    mask=data['mask']
    area=sparse.load_npz(lab/'support.npz')
    w=mask*smooth(area.sum(1).A1.reshape(mask.shape)/.135)
    w*=training_layout(mask.shape,px)
    a,b,c,d=meta['rect']
    goal=view['rgb'][b:d,a:c].astype('f')/255.@LUMA
    def photo(parent,j):
        return load_rgb(parent/f'{j:03d}.png')[b:d,a:c]@LUMA
    matrix=np.stack([photo(shot,i).ravel() for i in range(2,2+bs.OPT['order'])])
    J,details=bs.recover(matrix,area,data['labels'],opt['separate'])
    active=np.load(path/'joint.npy')
    n=len(data['ids'])
    fields=np.stack([(J[:,k:k+n]@active[k:k+n]).reshape(mask.shape) for k in (0,n)])
    settings=bs.OPT['profiles']
    ids=usable(settings)
    model=np.asarray(settings)[ids,:2]
    base=photo(chart,0)
    changes=np.stack([photo(chart,i)-base for i in ids])
    slope=correction(model,fields,changes,w,opt)
    predicted=np.einsum('ib,bhw->ihw',model,fields)
    corrected=np.einsum('ib,bhw->ihw',model*slope,fields)
    def residual(y):
        return np.sqrt((w*(changes-y)**2).sum()/(w.sum()*len(ids)))
    effect=slope*np.asarray(opt['exposure_curve'])
    J=J@sparse.diags(np.repeat(effect,n))
    control=dict(bs.OPT,solver=dict(bs.OPT['solver'],width_floor=opt['width_floor'],
                  width_peak=opt['width_peak'],cap_tone=opt['cap_tone']))
    lo,hi=bs.bounds(data,control)
    fn=penalty(J,base,goal,w,px,opt)
    initial=np.zeros(2*n)
    fit=minimize(fn,initial,method='L-BFGS-B',jac=True,bounds=list(zip(lo,hi,strict=True)),
             options=dict(maxiter=opt['steps'],maxcor=8,ftol=1.e-10,gtol=1.e-8))
    if not np.isfinite(fit.fun) or fit.fun>=fn(initial)[0]:
        raise bs.Unknown('No stable response for separate bright and dark controls')
    proof=dict(source=src.name,calibration=str(path.relative_to(CP)),basis=details,measured=slope,
           linear=[residual(predicted),residual(corrected)],effective=effect,
           samples=int((w>.05).sum()),loss=[fn(initial)[0],fit.fun],message=fit.message,
           steps=fit.nit,success=bool(fit.success),record=digest(path/'selection.json'))
    print('Bipolar calibration',proof['linear'],slope,proof['loss'],flush=True)
    np.save(lab/'coeff.npy',fit.x)
    write(lab/'response.json',proof)
    return data,fit.x


def capture(src,lab,view,opt=OPT):
    from .optical_series import series
    data,x=estimate(src,lab,view,opt)
    cfg=read(src/'params.json')
    bank=[bs.update(data,x,v) for v in opt['variants']]
    surfaces=[bs.finish(cfg,v[2]) for v in opt['variants']]
    sequence=bs.package(lab/'optical',bank,surfaces)
    directory=series(src,lab/'optical',view,'brow_scatter',sequence,list(range(len(bank))),
                   read(lab/'exposure.json')['rect'],opt['seed'],opt['probe'])
    return dict(path=directory,sequence=sequence,hash=digest(directory/'series.json'),
                device=read(directory/'series.json')[0]['device'])


def study(src,folder,view,opt=OPT):
    lab=folder/'measured'
    proof=capture(src,lab,view,opt)
    evaluate=bs.reader(lab,view)
    rows=[]
    for i in range(len(opt['variants'])):
        row=evaluate(proof['path']/f'{i:03d}.png')
        print('Power',i,*(round(row[part][key],6) for part in ['fit','held']
                        for key in ['cost','bright','power','bias']),flush=True)
        rows.append(row)
    idx=choice(rows,opt)
    out=dict(choice=idx,passed=guard(rows[0],rows[idx],opt),records=rows,source=proof)
    write(lab/'selection.json',out)
    return out


def proposal(parent,folder,cfg,view):
    """Use the last two unaltered-reflectivity variations to recalibrate the shaft response. Fit a separate energy objective on bright and dark strokes. Keep brow roots, and test on a held area and a new full exposure."""
    from .coverage import read_hair
    src=WORK/read(WORK/'follicular.json')['best']
    result=study(src,folder,view)
    if not result['passed']:
        raise bs.Unknown('Brow detail or colour did not generalize')
    spec=result['source']['sequence']
    k=result['choice']
    p,r=read_hair(parent,'brows')
    style=cfg['optical_scene']['filament']['brows']
    with np.load(folder/'measured/memory.npz') as terms:
        if (not np.array_equal(terms['p'],p) or not np.array_equal(terms['r'],r) or
                not np.array_equal(terms['base'],np.load(CP/style['file']))):
            raise bs.Unknown('Brow populations changed')
    with np.load(CP/spec['file']) as bank:
        new_r,new_c=bank['r'][k],bank['c'][k]
    bs.persist(folder,cfg,p,new_r,new_c,spec['options'][k])
    cfg.update(quality=OPT['samples'],native=dict(brow_scatter=dict(series=spec,index=k)))
    return dict(report=digest(folder/'measured/selection.json'),calibration=src.name,choice=k,
         variants=OPT['variants'][k],total=len(p),changed=int(np.sum(np.max(abs(r-new_r),axis=1)>.0001)))


def criterion(parent,folder,before,after):
    eligible,record=bs.criterion(parent,folder,before,after)
    return eligible and guard(record['before'],record['after']),record


if __name__=='__main__':
    from .revision import search
    initial=read(WORK/'brow_scatter.json')
    search('sightline','brow_power','p166_brow_power',proposal,criterion,
           'front left45 right45 eye face bare_face',
           '' if initial['initial']==initial['best'] else 'Brow fit already passed the independent test',
           errors=(bs.Unknown,))
