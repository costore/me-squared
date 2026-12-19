"""Joint optical calibration of brow diameter and pigmentation from independent Cycles variations."""
import numpy as np
from .common import CP,ROOT,read,write,digest
OPT=read(ROOT/'configs/brow-scatter.json')
WORK=CP/'feedback'


class Unknown(ValueError):
    pass


def basis(footprint,count):
    from .strand_codes import assignment,modulation
    # Different code bands separate darkening by coverage and brightening by
    # melanin concentration, even at the very same point on a single curve.
    label=assignment(footprint,count//2)
    labels=np.r_[label,label+count//2]
    return modulation(labels,count),labels


def recover(values,area,labels,noise):
    from scipy import sparse
    from .strand_codes import recover as positive
    n=area.shape[1]
    if values.ndim!=2 or len(labels)!=2*n or noise<0.:
        raise ValueError('Bad paired filament observations')
    # A sign constraint eliminates crosstalk at self-occlusions. A change
    # in colour or radius can be undetectable and then receives no support.
    negative,low=positive(-values,area,labels[:n],noise*2.)
    bright,high=positive(values,area,labels[n:],noise*2.)
    matrix=sparse.hstack([-.5*negative,.5*bright],format='csr')
    return matrix,dict(width=low,pigment=high,columns=matrix.shape[1],nonzero=matrix.nnz)


def extent(r,base,opt=OPT):
    step=opt['step']
    if (r.ndim!=2 or len(base)!=len(r) or np.min(r)<=0. or
       np.max(r)>step['cap_mm'] or not np.isfinite(r).all() or not np.all((base>=0.)&(base<=1.))):
        raise ValueError('Invalid brow radius or shade')
    width=np.minimum(step['width'],step['cap_mm']/r.max(1)-1.)
    low=np.maximum(0.,base-step['tone'])
    high=np.minimum(1.,base+2.*step['tone'])
    return .5*(low+high),width,.5*(high-low)


def enact(r,c,ids,dye_width,dye_tone,opt=OPT):
    if (not len(ids)==len(np.unique(ids))==len(dye_width)==len(dye_tone) or
           np.min(ids)<0 or np.max(ids)>=len(c)):
        raise ValueError('Bad shaft indices')
    b=r.copy()
    t=c.copy()
    b[ids]*=1.+dye_width[:,None]
    t[ids]+=dye_tone
    if (np.min(b)<=0. or not np.isfinite(b).all() or np.max(b)>opt['step']['cap_mm']+.000001
        or np.any((t<-.00001)|(t>1.00001)) or not np.isfinite(t).all()):
        raise ValueError('Proposed brow variation violates radius or colour')
    return b,np.clip(t,0.,1.)


def prepare(src,lab,view,opt=OPT):
    from scipy import sparse
    from .anchor import Contact
    from .coverage import read_hair
    from .hair_density import footprint
    from .coded_fibres import supports
    from .raster import sample
    from .camera import Camera
    from .strand_codes import footprint_blur
    from .regions import smooth
    cfg=read(src/'params.json')
    style=cfg['optical_scene']['filament']['brows']
    if digest(CP/style['file'])!=style['sha']:
        raise ValueError('Changed base brow pigment')
    tone=np.load(CP/style['file'])
    p,r=read_hair(src,'brows')
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    xy=cam.project(p)+np.asarray(opt['offset_px'])
    q,px=supports(view,'brows')
    y,x=np.where(q>.003)
    h,w=q.shape
    if not len(x):
        raise Unknown('No eyebrow mask')
    pad=int(np.ceil(opt['pad_px']*px))
    a,b,c,d=map(int,[max(0,x.min()-pad),max(0,y.min()-pad),min(w,x.max()+pad),min(h,y.max()+pad)])
    shape=(d-b,c-a)
    skin=Contact.surface(CP/cfg['material']['bake_dir'])
    depth=skin.distance(p)[0]
    visibility=smooth((depth+r)/(2.*r+.00001))
    strength=sample(q,xy).max(1)
    local=xy-[a,b]
    diam=2.*r*cam.f/cam.depth(p)
    raw=footprint(local,diam,visibility,shape,1.)
    active=footprint_blur(raw,shape,opt['projected_sigma']*px)
    mass=active.sum(axis=0).A1
    eligible=(mass>opt['min_area']*px*px)&(strength>.64)
    ids=np.flatnonzero(eligible)
    if len(ids)<77:
        raise Unknown('Insufficient exposed brow shafts')
    active=active[:,ids].tocsr()
    active.data[active.data<.00056]=0.
    active.eliminate_zeros()
    code,labels=basis(active,opt['order'])
    mid,width,colour=extent(r[ids],tone[ids],opt)
    rng=np.random.default_rng(opt['seed'])
    tests=rng.choice([-1.,1.],(opt['reserved'],code.shape[1])).astype('f')
    lab.mkdir(exist_ok=True,parents=True)
    sparse.save_npz(lab/'support.npz',active)
    np.savez_compressed(lab/'memory.npz',ids=ids,xy=local[ids].astype('f'),r=r,base=tone,center=mid,width=width,
                         tone=colour,mask=q[b:d,a:c],mass=mass[ids],labels=labels,px=px,code=code,tests=tests,p=p)
    meta=dict(source=digest(src/'portrait.blend'),rect=[a,b,c,d],memory=digest(lab/'memory.npz'),
              support=digest(lab/'support.npz'),settings=opt)
    write(lab/'exposure.json',meta)
    return meta


def probes(data):
    r,c,ids=data['r'],data['base'],data['ids']
    pair=[(r,c)]
    values=np.vstack([np.zeros(2*len(ids)),data['code'],data['tests']])
    dc=data['center']-c[ids]
    for row in values:
        a,b=np.split(row,2)
        pair.append(enact(r,c,ids,a*data['width'],dc+b*data['tone']))
    return pair


def package(lab,bank,options=None):
    file=lab/'sequence.npz'
    rad=np.stack([v[0] for v in bank]).astype('f')
    tones=np.stack([v[1] for v in bank]).astype('f')
    lab.mkdir(exist_ok=True,parents=True)
    if not file.is_file():
        tmp=file.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,r=rad,c=tones)
        tmp.replace(file)
    with np.load(file) as data:
        if not np.array_equal(rad,data['r']) or not np.array_equal(tones,data['c']):
            raise ValueError('Different brow sequence')
    return dict(file=str(file.relative_to(CP)),sha=digest(file),steps=len(bank),options=options)


def control(spec):
    import bpy
    from .fibre_optics import shafts
    asset=CP/spec['file']
    if digest(asset)!=spec['sha']:
        raise ValueError('Different radii or pigment')
    with np.load(asset) as array:
        r,t=array['r'],array['c']
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='brows')
    attrs=obj.data.attributes
    n=len(obj.data.curves)
    if t.shape!=(spec['steps'],n) or r.shape[:2]!=t.shape:
        raise ValueError('Brow population changed')
    def measure():
        a=np.empty(len(attrs['radius'].data),'f')
        b=np.empty(n,'f')
        attrs['radius'].data.foreach_get('value',a)
        attrs['Filament pigment'].data.foreach_get('value',b)
        return a.reshape(n,-1)*1000.,b
    a,b=measure()
    if max(abs(a-r[0]).max(),abs(b-t[0]).max())>.000023:
        raise ValueError('Starting width or shade differs in Blender')
    def apply(i):
        if spec.get('options'):
            shafts(dict(parts=dict(brows=spec['options'][i])))
        attrs['radius'].data.foreach_set('value',np.ascontiguousarray(r[i]*.001,'f').ravel())
        attrs['Filament pigment'].data.foreach_set('value',np.ascontiguousarray(t[i],'f'))
        obj.data.update_tag()
        bpy.context.view_layer.update()
        u,v=measure()
        if np.max(abs(u-r[i]))>.000002 or not np.array_equal(v,t[i]):
            raise ValueError('Inconsistent optical attributes')
        return dict(index=i,curves=n,root_radius_mm=float(u[:,0].mean()),tint=float(v.mean()),
                    max_error_mm=float(abs(u-r[i]).max()),changed=int(np.sum(abs(v-b)>.00001)))
    return apply


def capture(src,lab,view,opt=OPT):
    from .optical_series import series
    file=lab/'exposure.json'
    meta=read(file) if file.exists() else prepare(src,lab,view,opt)
    if (meta['memory']!=digest(lab/'memory.npz') or meta['support']!=digest(lab/'support.npz') or
            meta['source']!=digest(src/'portrait.blend') or meta['settings']!=opt):
        raise ValueError('Brow source or measurements changed')
    with np.load(lab/'memory.npz') as z:
        bank=probes(dict(z))
    spec=package(lab/'controls',bank)
    folder=series(src,lab/'controls',view,'brow_scatter',spec,list(range(len(bank))),meta['rect'],
                  opt['seed'],opt['probe_samples'])
    return dict(path=folder,plan=digest(folder/'plan.json'),count=len(bank),
                backend=read(folder/'series.json')[0]['device'])


def evaluate_basis(B,k,target,w):
    y=np.asarray(k@B.T)
    a=np.broadcast_to(w.ravel(),y.shape)
    power=np.sum(a*target**2)
    energy=np.sum(a*y*y)
    if y.shape!=target.shape or not power>1.e-7 or energy<1.e-7:
        raise ValueError('No measured variation')
    return dict(corr=np.sum(a*y*target)/np.sqrt(energy*power),
                ratio=np.sum(a*abs(y-target))/np.sum(a*abs(target)),scale=np.sqrt(energy/power))


def objective(B,base,target,weight,px,opt=OPT):
    import cv2 as cv
    w=weight.astype('d')
    if not np.isfinite(w).all() or w.min()<0. or w.sum()<1.:
        raise Unknown('No useful exposure data')
    ref=target.astype('d')
    start=base.astype('d')
    cfg=opt['solver']
    size=cfg['sigma']*px
    def filt(data):
        return cv.GaussianBlur(data,(0,0),size,borderType=cv.BORDER_CONSTANT)
    denom=np.maximum(.00001,filt(w))
    def band(x):
        return x-filt(w*x)/denom
    def back(x):
        return x-w*filt(x/denom)
    kernel=cfg['knee']
    def huber(v):
        z=np.hypot(kernel,v)
        return kernel*np.sum(w*(z-kernel)),w*v*kernel/z
    target_band=band(ref)
    goal=np.linalg.norm(np.sqrt(w)*target_band)
    n=B.shape[1]//2
    reg=np.repeat([cfg['guard'],cfg['roughness']],n)
    def calculate(x):
        signal=(B@x).reshape(w.shape)
        current=start+signal
        low,j= huber(current-ref)
        detail=band(current)
        high,g=huber(detail-target_band)
        norm=np.sqrt(np.sum(w*detail*detail)+1.e-12)
        extra=cfg['target_energy']*(norm-goal)
        gradient=cfg['subdue']*j+back(cfg['delta']*g+extra*(w*detail/norm))
        value=cfg['subdue']*low+cfg['delta']*high+.5*(extra*(norm-goal)+np.dot(x*reg,x))
        return value,B.T@gradient.ravel()+reg*x
    return calculate


def fit(B,base,photo,w,px,low,high,opt=OPT):
    from scipy.optimize import minimize
    design=objective(B,base,photo,w,px,opt)
    start=np.zeros(B.shape[1])
    solution=minimize(design,start,jac=True,method='L-BFGS-B',bounds=list(zip(low,high,strict=True)),
                  options=dict(maxiter=opt['solver']['steps'],ftol=1.e-11,gtol=1.e-8,maxcor=12))
    if not np.isfinite(solution.fun):
        raise Unknown('Unstable calibration')
    return solution.x,dict(before=design(start)[0],after=solution.fun,reason=solution.message,
                iterations=solution.nit,converged=bool(solution.success))


def bounds(d,opt=OPT):
    solver=opt['solver']
    width=d['width']
    shade=d['tone']
    q=d['base'][d['ids']]
    r=d['r'][d['ids']].max(1)
    eps=np.maximum(.00001,width)
    high=np.minimum(solver['width_peak'],opt['step']['cap_mm']/r)-1.
    low=np.full(len(r),solver['width_floor']-1.)
    return (np.r_[low/eps,-q/shade],
            np.r_[np.maximum(0.,high)/eps,np.maximum(0.,solver['cap_tone']-q)/shade])


def update(d,sol,settings):
    radius,paint=np.split(sol,2)
    return enact(d['r'],d['base'],d['ids'],d['width']*radius*settings[0],d['tone']*paint*settings[1])


def guarded(a,b):
    from .brow_albedo import qualified
    return qualified(a,b)


def select(rows):
    from .brow_albedo import choice
    return choice([r['fit'] for r in rows])


def analyze(src,lab,view,opt=OPT):
    from scipy import sparse
    from .feedback import load_rgb
    from .coded_fibres import training_layout
    from .regions import smooth
    from .transport import LUMA
    receipt=capture(src,lab,view,opt)
    meta=read(lab/'exposure.json')
    with np.load(lab/'memory.npz') as z:
        data=dict(z)
    a,b,c,d=meta['rect']
    shape=data['mask'].shape
    target=view['rgb'][b:d,a:c].astype('f')/255.@LUMA
    mask=data['mask']
    area=sparse.load_npz(lab/'support.npz')
    coverage=area.sum(1).A1.reshape(shape)
    weight=mask*smooth(coverage/.135)
    px=float(data['px'])
    keep=training_layout(shape,px)
    def img(i):
        return (load_rgb(receipt['path']/f'{i:03d}.png')[b:d,a:c]@LUMA).ravel()
    plates=np.stack([img(i) for i in range(receipt['count'])])
    n=opt['order']
    J,stats=recover(plates[2:2+n],area,data['labels'],opt['separate'])
    validation=evaluate_basis(J,data['tests'],plates[n+2:]-plates[1],weight)
    # Predict variations at the current, unmodified scene. The midpoint
    # exposure is an independent absolute measurement, not the initial fit.
    coeff,log=fit(J,plates[0].reshape(shape),target,weight*keep,px,*bounds(data,opt),opt)
    check=opt['screen']
    valid=bool(validation['corr']>=check['corr'] and validation['ratio']<check['prediction'])
    evidence=dict(measurement=receipt,design=stats,held=validation,solver=log,valid=valid)
    write(lab/'response.json',evidence)
    np.save(lab/'joint.npy',coeff)
    return data,coeff,evidence,weight,keep


def finish(cfg,t):
    if not 0.<=t<=1.:
        raise ValueError('Invalid glint blend')
    optical=cfg['optical_scene']
    rho=cfg['groom']['specular']['brows']
    base=dict(roughness=optical['filament']['brows']['roughness'],reflection=rho,secondary=.83*rho,random=.264)
    base.update(optical['detailed'].get('optics',{}).get('shafts',{}).get('parts',{}).get('brows',{}))
    target=dict(reflection=.8,secondary=.65,roughness=.268)
    return {key:x+t*(target.get(key,x)-x) for key,x in base.items()}


def persist(folder,cfg,p,r,c,finish):
    import shutil
    source=CP/cfg.get('hair_variant','07_groom')
    dst=folder/'strands'
    dst.mkdir(exist_ok=True)
    groups=read(source/'groom.json')
    for name in groups:
        if name!='brows':
            shutil.copyfile(source/(name+'.npz'),dst/(name+'.npz'))
    groups['brows']=dict(count=len(p),mean_radius_mm=r[:,0].mean(),
        length_mm=np.mean(np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)))
    np.savez(dst/'brows.npz',positions=p,radii=r)
    write(dst/'groom.json',groups)
    with np.load(folder/'bindings.npz') as z:
        bindings=dict(z)
    bindings['brows']=np.zeros_like(p[:,0])
    np.savez(folder/'bindings.npz',**bindings)
    cfg['hair_variant']=str(dst.relative_to(CP))
    cfg['groom'].update(brows_radius=1.,brows_length=1.)
    optical=cfg['optical_scene']
    paint=dst/'brows.npy'
    np.save(paint,c)
    optical['filament']['brows'].update(file=str(paint.relative_to(CP)),sha=digest(paint))
    parts=optical['detailed'].setdefault('optics',{}).setdefault('shafts',{}).setdefault('parts',{})
    parts['brows']=finish


def reader(lab,view):
    from scipy import sparse
    from .brow_albedo import measure
    from .coded_fibres import training_layout
    from .regions import smooth
    from .feedback import load_rgb
    from .transport import LUMA
    a,b,c,d=read(lab/'exposure.json')['rect']
    with np.load(lab/'memory.npz') as z:
        mask,px=z['mask'],float(z['px'])
    area=sparse.load_npz(lab/'support.npz')
    w=mask*smooth(area.sum(1).A1.reshape(mask.shape)/.135)
    keep=training_layout(mask.shape,px)
    target=view['rgb'][b:d,a:c].astype('f')/255.@LUMA
    def judge(path):
        y=load_rgb(path)[b:d,a:c]@LUMA
        return dict(fit=measure(target,y,w,keep,px),held=measure(target,y,w,~keep,px))
    return judge


def bracket(parent,folder,view,opt=OPT):
    from .optical_series import series
    lab=folder/'measured'
    data,coeff,evidence,_,_=analyze(parent,lab,view,opt)
    if not evidence['valid']:
        raise Unknown('Changes in brow visibility could not be predicted on independent exposures')
    cfg=read(parent/'params.json')
    bank=[update(data,coeff,x) for x in opt['profiles']]
    options=[finish(cfg,x[2]) for x in opt['profiles']]
    spec=package(lab/'check',bank,options)
    rect=read(lab/'exposure.json')['rect']
    directory=series(parent,lab/'check',view,'brow_scatter',spec,list(range(len(bank))),rect,
                     opt['seed']+1,opt['check_samples'])
    judge=reader(lab,view)
    scores=[judge(directory/f'{i:03d}.png') for i in range(len(bank))]
    idx=select(scores)
    valid=guarded(scores[0],scores[idx])
    record=dict(accepted=valid,choice=idx,scores=scores,spec=spec,series=digest(directory/'series.json'),
                source=parent.name,backend=read(directory/'series.json')[0]['device'],response=evidence)
    write(lab/'selection.json',record)
    print('Brow calibration',idx,valid,scores[0]['held'],scores[idx]['held'],flush=True)
    return record,data['p'],bank[idx]


def proposal(parent,folder,cfg,view):
    """Estimate changes in diameter and pigment from separate optical variations on the same eyebrow curves. Preserve the measured positions and validate brightness, optical contrast and the power of fine strands in another exposure before using the result."""
    report,p,(r,c)=bracket(parent,folder,view)
    if not report['accepted']:
        raise Unknown('No paired brow exposure passed the independent optical tests')
    index=report['choice']
    spec=report['spec']
    persist(folder,cfg,p,r,c,spec['options'][index])
    cfg.update(quality=OPT['samples'],native=dict(brow_scatter=dict(series=spec,index=index)))
    with np.load(CP/spec['file']) as f:
        changes=np.abs(r[:,0]-f['r'][0,:,0])
    return dict(exposure=digest(folder/'measured/selection.json'),choice=index,settings=OPT['profiles'][index],
                shaft_changes=int((changes>.0001).sum()),max_radius_shift_mm=changes.max(),root_shift_mm=0.)


def install(folder,spec):
    write(folder/'measured/edit.json',control(spec['series'])(spec['index']))


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .analyze_photos import selected
    judge=reader(folder/'measured',selected()[0])
    a,b=[judge(d/'matched.png') for d in [parent,folder]]
    result=consistency(parent,folder,before,after,['brows','skin'])
    g=OPT['screen']
    ok=(guarded(a,b) and result['dino'][1]<result['dino'][0]*g['dino']
        and result['regional'][1,0]<result['regional'][0,0]*g['feature']
        and result['delta_e'][1,0]<result['delta_e'][0,0]+g['color']
        and result['aligned'][1]>result['aligned'][0]-g['aligned'])
    return bool(ok),dict(before=a,after=b,edit=read(folder/'measured/edit.json'),**result)


if __name__=='__main__':
    from .revision import search
    parent=WORK/read(WORK/'follicular.json')['best']
    ready='brows' in read(parent/'params.json').get('optical_scene',{}).get('filament',{})
    search('follicular','brow_scatter','p163_brow_film',proposal,criterion,
           'front left45 right45 face bare_face eye','' if ready else 'No measured brow attributes',
           errors=(Unknown,))
