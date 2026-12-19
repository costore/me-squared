"""Spatial sensitivity of actual Cycles skin to pigmentation, oil, scattering and normal strength."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import cv2 as cv
import numpy as np
from scipy import sparse
from scipy.linalg import hadamard
from scipy.optimize import minimize
from .common import ROOT,CP,TEX,read,write,digest
from .regions import masks,smooth,blur,inflate,linear,srgb
from .raster import sample
from .feedback import load_rgb
from .transport import LUMA


class DifferentialFailure(ValueError):
    """All control images contradict the proposed optical derivatives."""


def trust_map(check,regions):
    trust=np.zeros_like(next(iter(regions.values())))
    for k,d in check.items():
        if d['accepted']:
            trust=np.maximum(trust,regions[k])
    if not np.any(trust):
        raise DifferentialFailure('Measured derivatives failed their control rendering')
    return trust


def design():
    # Odd Walsh columns are independent of every quadratic interaction:
    # the bitwise XOR of any two odd columns is even.
    return hadamard(16)[:,1::2].astype('f')


def unmix(code,images):
    if len(code)!=len(images):
        raise ValueError('Missing material experiment')
    basis=np.asarray(code,dtype='f')
    means=images.mean(0)
    J=np.tensordot(images,basis/len(code),axes=(0,0))
    return means,J


def lattice(xy,dims,spacing):
    """Four nonnegative coefficients per observation, in pixel coordinates."""
    shape=tuple(1+int(np.ceil(d/spacing)) for d in dims[::-1])
    norm=np.ascontiguousarray(xy,dtype='d')/spacing
    norm=np.clip(norm,0.,np.array(shape[::-1])-1.00001)
    point=np.floor(norm).astype('i')
    sub=norm-point
    indices=[];values=[]
    for x,y in ((0,0),(1,0),(0,1),(1,1)):
        indices.append((point[:,1]+y)*shape[1]+point[:,0]+x)
        values.append(np.abs((1.-x-sub[:,0])*(1.-y-sub[:,1])))
    n=len(xy)
    return sparse.csr_matrix((np.stack(values,1).ravel(),np.stack(indices,1).ravel(),
           4*np.arange(n+1,dtype='i')),shape=(n,int(np.prod(shape)))),shape


def estimate(matrix,shape,response,delta,weights,opt):
    """Robust bounded least squares on a piecewise bilinear field with first differences."""
    h,w=shape
    channels=response.shape[1]
    norm=weights.mean()
    if norm<=1.e-10:
        raise ValueError('No supported material measurements')
    weights=weights/norm
    scale=len(delta)/np.count_nonzero(np.diff(matrix.tocsc().indptr))
    limit=np.asarray(opt['limit'],'d')
    if len(limit)!=channels or not np.isfinite(response).all():
        raise ValueError('Invalid material coefficients')
    width=opt['clip']
    response=np.ascontiguousarray(response,dtype='d')
    graph=sparse.vstack((sparse.kron(sparse.eye(h),sparse.diags([-1,1],[0,1],shape=(w-1,w))),
                         sparse.kron(sparse.diags([-1,1],[0,1],shape=(h-1,h)),sparse.eye(w))))
    smooth_penalty=(graph.T@graph).tocsr()
    regular=scale*(sparse.eye(h*w)*opt['ridge']+opt['smooth']*smooth_penalty)
    def objective(p):
        a=p.reshape(-1,channels)
        diff=np.einsum('ij,ij->i',matrix@a,response)-delta
        den=np.hypot(diff,width)
        loss=width*np.dot(weights,den-width)
        gradient=matrix.T@(response*(weights*diff*(width/den))[:,None])
        penalty=(regular@a)
        return loss+.5*np.sum(penalty*a),(gradient+penalty).ravel()
    init=np.zeros(h*w*channels)
    out=minimize(objective,init,method='L-BFGS-B',jac=True,bounds=list(zip(-limit,limit))*(h*w),
                 options=dict(maxiter=opt['steps'],ftol=1.e-12,gtol=1.e-6,maxcor=16))
    if not np.all(np.isfinite(out.x)):
        raise ValueError('Invalid regularized response fit')
    solution=out.x.reshape(-1,channels)
    pred=np.einsum('ij,ij->i',matrix@solution,response)
    return solution,dict(iterations=out.nit,termination=str(out.message),success=bool(out.success),
            before=np.average(abs(delta),weights=weights),after=np.average(abs(delta-pred),weights=weights),
            measured=len(delta),lattice=shape)


def transfer(scores,visible,units):
    return np.exp(scores*np.asarray(units,'f')*visible[:,None])


def dense(coefficients,shape,size,spacing):
    y,x=np.mgrid[:size[1],:size[0]].astype('f')/spacing
    return sample(np.asarray(coefficients,'f').reshape(*shape,-1),np.dstack([x,y]))


def check_differential(predicted,actual,mask):
    rms=lambda f:np.sqrt(np.average(np.mean(f*f,axis=2),weights=mask))
    denom=max(.00001,rms(actual))
    relative=rms(predicted-actual)/denom
    gain=np.sum(predicted*actual*mask[:,:,None])/max(.000001,np.sum(mask[:,:,None]*actual**2))
    return dict(error_ratio=relative,correlated_fraction=gain,response_rms=denom,
                accepted=bool(relative<.642 and .54<gain<1.52))


def suppress(field,shadows):
    """Do not ask pigmentation to reproduce the moving shadow of a lens or nose."""
    limit=np.array([.934,.934,.934,.707,.677,.694,.562,.641],'f')
    return field*(1.-shadows[:,:,None]*limit)


def capture(parent,folder,opt):
    from .runtime import blender
    where=folder/'sensitivity'
    where.mkdir(exist_ok=True)
    target=where/'schedule.json'
    final=where/'complete.json'
    code=design()
    test=np.asarray(opt['test'],'f')
    values=np.exp(np.asarray(opt['units'])*np.vstack([code,test,-test]))
    rows=dict(scene=digest(parent/'portrait.blend'),options=opt,ratios=values.tolist())
    if target.exists() and read(target)!=rows:
        raise ValueError('A partial spatial study belongs to a different scene')
    write(target,rows)
    if not final.is_file() or any(not (where/('%02d.exr'%k)).is_file() for k in range(len(values))):
        blender('spatial-pbr','probe_spatial',where,file=parent/'portrait.blend',log=folder/'probe.log')
    if read(final)['count']!=len(values) or read(final)['settings']!=digest(target):
        raise ValueError('Incomplete material measurements')
    return where


def measure(path,camera,opt):
    from .practicals import to_display
    def read_im(i):
        file=path/('%02d.exr'%i)
        if read(file.with_suffix('.json'))['sha']!=digest(file):
            raise ValueError('Sensitivity frame hash mismatch')
        raw=cv.imread(str(file),cv.IMREAD_UNCHANGED)
        if raw is None or raw.ndim!=3 or not np.isfinite(raw).all():
            raise ValueError('Invalid Cycles response')
        value=np.ascontiguousarray(raw[:,:,:3][:,:,::-1],dtype='f')
        return to_display(value,camera['gamma'],camera['exposure'])
    code=design()
    count=len(code)
    base,field=unmix(code,np.stack([read_im(i) for i in range(count)]))
    diff=(read_im(count)-read_im(count+1))*.5
    return base,field,diff


def resized_mask(view,size):
    from .evaluate import sample_regions
    from .reflectance import protected
    px=view['row']['face_width_px']/710.
    parts=sample_regions(view)
    m=masks(view)
    guard=inflate(np.maximum.reduce([m['frame'],m['eyes'],m['brow'],m['nostrils'],m['scalp']]),4.1*px)
    valid=1.-blur(guard,1.42*px)
    profile=parts['skin']+.77*parts['nose']+1.64*parts['lips']+.68*parts['periocular']
    blocked=protected(view)
    def resize(img):
        return cv.resize(img.astype('f'),size,interpolation=cv.INTER_AREA)
    evidence=valid*(1.-.964*blocked)*profile
    masks0={k:resize(parts[k]) for k in ['skin','lips','nose','forehead','periocular','cheek_left','cheek_right']}
    return resize(evidence),resize(blocked),masks0


def statistics(base,target,jac,trust,ids,px):
    """Colour, band contrast and band energy. Normalized filters ignore all held observations."""
    trust=np.minimum(1.,trust.astype('f'))
    def gather(v):
        return v.reshape(-1,*v.shape[2:])[ids]
    def filtered(v,width):
        def filter0(im):
            return cv.GaussianBlur(im,(0,0),width*px)
        denom=np.maximum(.005,filter0(trust))
        if v.ndim==2:
            return filter0(v*trust)/denom
        return filter0(v*trust[:,:,None])/denom[:,:,None]
    response=[gather(jac)]
    goals=[gather(target-base)]
    importance=[np.broadcast_to([1.,1.25,1.],(len(ids),3))]
    luma=np.concatenate([(base@LUMA)[:,:,None],(target@LUMA)[:,:,None],
                       np.einsum('hwci,c->hwi',jac,LUMA)],2)
    prev=luma
    for width,energy,spatial,power in [(1.47,5.3,.83,.52),(4.73,7.1,.74,.46),(9.67,10.21,.32,.12)]:
        current=filtered(luma,width)
        band=prev-current
        b=gather(band)
        response.append(b[:,None,2:])
        goals.append(b[:,1:2]-b[:,0:1])
        importance.append(np.full((len(ids),1),spatial))
        moments=gather(filtered(np.concatenate([band[:,:,:2]**2,band[:,:,0:1]*band[:,:,2:]],2),energy))
        amp=np.sqrt(.000069+moments[:,:2])
        response.append((moments[:,2:]/amp[:,:1])[:,None,:])
        goals.append(amp[:,1:2]-amp[:,:1])
        importance.append(np.full((len(ids),1),power))
        prev=current
    return np.concatenate(response,axis=1),np.concatenate(goals,axis=1),np.concatenate(importance,axis=1)


def score(reference,prediction,masks,held,radius):
    def energy(img):
        y=img@LUMA
        return np.sqrt(.0001+blur((y-blur(y,radius*1.69))**2,radius*5.37))
    shape=abs(energy(reference)-energy(prediction))
    error=abs(reference-prediction).mean(2)
    record={}
    cost=error+.72*shape
    for k,m in masks.items():
        if (m*held).sum()>42:
            record[k]=np.average(cost,weights=m*held)
    if not record:
        raise ValueError('No material response validation regions')
    return np.mean(list(record.values())),record


def calibrate(folder,parent,cfg,view,opt):
    from .generate_textures import png
    cv.setNumThreads(6)
    dest=capture(parent,folder,opt)
    base,J,delta=measure(dest,cfg['camera'],opt)
    h,w=base.shape[:2]
    resize=lambda x:cv.resize(x,(w,h),interpolation=cv.INTER_AREA)
    px=view['row']['face_width_px']/710.*w/view['rgb'].shape[1]
    match=resize(load_rgb(parent/'matched.png'))
    src=resize(view['rgb'].astype('f')/255.)
    area,cast,maps=resized_mask(view,(w,h))
    predicted=np.einsum('hwci,i->hwc',J,np.array(opt['test'],'f'))
    smooth_pair=[blur(a,2.38*px) for a in [predicted,delta]]
    check={k:check_differential(*smooth_pair,m*area) for k,m in maps.items() if (m*area).sum()>174.}
    try:
        trust=trust_map(check,maps)
    except DifferentialFailure:
        write(folder/'rejected_derivatives.json',check)
        raise
    trust=blur(trust,2.47*px)
    y,x=np.ogrid[:h,:w]
    tile=opt['holdout_block']
    held=((x//tile+3*(y//tile))%7==1)
    training=area*trust*(1.-held)
    ids=np.flatnonzero(training>.035)
    rng=np.random.default_rng(opt['seed'])
    prob=np.sqrt(training.ravel()[ids].astype('d'))
    ids=rng.choice(ids,min(len(ids),opt['site_count']),replace=False,p=prob/prob.sum())
    coords=np.c_[ids%w,ids//w]
    response,difference,weight=statistics(match,src,J,training,ids,px)
    spacing=px*opt['spacing_px']
    matrix,shape=lattice(np.repeat(coords,difference.shape[1],axis=0),(w,h),spacing)
    value=weight*training.ravel()[ids,None]
    field,stats=estimate(matrix,shape,response.reshape(-1,8),difference.ravel(),value.ravel(),opt)
    grid=dense(field,shape,(w,h),spacing)
    # Continue estimates smoothly across excluded lenses and weak observation edges.
    blend=blur(np.clip(area*trust,0.,1.),5.17*px)
    grid=suppress(grid,cast.astype('f'))*smooth((blend-.019)/.54)[:,:,None]
    change=np.einsum('hwci,hwi->hwc',J,grid)
    ref_energy=score(src,match,maps,held*(area*trust),px)
    trials=[]
    for value in opt['pressure']:
        loss,zones=score(src,np.clip(match+change*value,0.,1.),maps,held*(area*trust),px)
        trials.append(dict(scale=value,cost=loss,zones=zones))
    best=min(trials,key=lambda a:a['cost'])
    grid*=best['scale']
    np.savez(folder/'fields.npz',grid=grid,hold=held,weight=area*trust)
    png(folder/'albedo_gain.png',.5+.59*grid[:,:,:3])
    png(folder/'material_gain.png',.5+.59*grid[:,:,3:6])
    png(folder/'response_check.png',np.clip(.5+(smooth_pair[0]-smooth_pair[1])*5.8,0.,1.))
    record=dict(differential=check,fit=stats,initial=ref_energy,selected=best,tests=trials,
           test_sites=int(np.count_nonzero(held&(area*trust>.1))),note='Held blocks are out of this local update only, not independent photographs.')
    write(folder/'estimate.json',record)
    return record


def apply(parent,folder,cfg,opt,view):
    from .generate_textures import RAW,png,load_level,pad,_gutter
    from .dermal_solver import shared_indices
    from .local_fit import project
    from .intrinsic import atlas_image
    from .pigment import write_color
    from .mesh_audit import match_seams
    valid=np.load(RAW/'valid.npy')
    mapping=folder/'registered.npz'
    if not mapping.is_file():
        project(folder)
    with np.load(mapping) as data:
        active,ids=shared_indices(valid,data['index'])
        screen=data['screen'][active]
        weight=data['trust'][active]
    with np.load(folder/'fields.npz') as f:
        grid=f['grid']
    size=np.array(grid.shape[1::-1],'f')/view['rgb'].shape[1::-1]
    local=sample(grid,(screen+.5)*size-.5)
    ratios=transfer(local,smooth(weight/.93),opt['units']).astype('f')
    record=dict(n=int(len(ids)),active=int((np.max(abs(ratios-1.),axis=1)>.003).sum()))
    color=linear(load_rgb(parent/'albedo.png')[valid])
    color[ids]*=ratios[:,:3]
    record['seams']=write_color(folder,valid,color)
    _,_,q,uv=load_level(0,1)
    gutter=_gutter(valid,24)
    def emit(name,values):
        atlas=pad(atlas_image(valid,values),valid,24,gutter)
        atlas=match_seams(q,uv,atlas,9.)
        png(folder/(name+'.png'),atlas,16)
    material=cfg['material']
    for j,key in enumerate(['roughness','specular','subsurface'],3):
        path=parent/(key+'.png')
        if not path.exists():
            path=TEX/path.name
        im=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        f=im[valid].astype('f')/np.iinfo(im.dtype).max
        before=f[ids]
        lower,upper={'roughness':(.257,.82),'specular':(.105,.83),'subsurface':(.08,.79)}[key]
        # Existing values that already extend beyond the local limits are
        # untouched unless the adjustment moves in the physically supported direction.
        f[ids]=np.clip(before*ratios[:,j],np.minimum(before,lower),np.maximum(before,upper))
        record[key]=dict(mean_abs_change=np.mean(abs(f[ids]-before)),
              changes=np.percentile(f[ids]-before,[1,5,50,95,99]))
        emit(key,f)
    oil=material['epidermis']
    film=cv.imread(str(CP/oil['map']),cv.IMREAD_UNCHANGED)
    f=film[valid][:,::-1].astype('f')/np.iinfo(film.dtype).max
    f[ids,:2]=np.clip(f[ids,:2]*ratios[:,6:8],0.,1.)
    emit('film',f)
    film_path=folder/'film.png'
    oil.update(map=film_path.relative_to(CP).as_posix(),sha=digest(film_path))
    cfg['quality']=opt['samples']
    return record


def proposal(parent,folder,cfg,view):
    """Measure a 16-exposure orthogonal perturbation of the eight coupled skin parameters. Validate on an independent pair of physical renderings. Apply local, smooth, bounded adjustments to observed skin."""
    opt=read(ROOT/'configs/spatial-pbr.json')
    target=folder/'estimate.json'
    if not target.exists():
        calibrate(folder,parent,cfg,view,opt)
    result=read(target)
    maps=apply(parent,folder,cfg,opt,view)
    return dict(calibration=result,maps=maps,options=opt)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    v=selected()[0]
    with np.load(folder/'fields.npz') as f:
        hold=f['hold']*f['weight']
    opt=read(folder/'changes.json')['updates']['options']
    shape=hold.shape[::-1]
    src=cv.resize(v['rgb'].astype('f')/255.,shape,interpolation=cv.INTER_AREA)
    masks0=resized_mask(v,shape)[2]
    scale=v['row']['face_width_px']/710.*shape[0]/v['rgb'].shape[1]
    items=[score(src,load_rgb(p/'matched.png',shape),masks0,hold,scale) for p in [parent,folder]]
    data=consistency(parent,folder,before,after,list(masks0))
    ok=items[1][0]<items[0][0] and (data['color_improved'] or data['feature_improved'])
    return ok,dict(observed_block_scores=items,**data)
