"""Fit actual strand thickness with a sparse image-formation operator and measured self-shadowing."""
import cv2 as cv
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from .common import CP,ROOT,CONFIG,read,write
from .runtime import blender
from .feedback import load_rgb
from .regions import smooth,blur,masks,inflate
from .evaluate import sample_regions
from .generate_textures import load_level,png
from .bake import recompute
from .reconstruct_face import restore
from .face_model import triangulate
from .raster import sample,rasterize,interpolate


def footprint(lines,width,visibility,shape,scale):
    """Bilinearly splat projected line area into a sparse cell by strand matrix."""
    h,w=(int(np.ceil(n/scale)) for n in shape)
    size=len(lines)
    step=lines[:,1:]-lines[:,:-1]
    length=np.linalg.norm(step,axis=2)
    D=width*np.clip(visibility,0.,1.)
    width=.5*(D[:,1:]+D[:,:-1])
    count=np.maximum(1,np.minimum(18,np.ceil(length*1.64/scale))).astype('i')
    area=length*width/(scale**2*count)
    a,j=np.where(area>1.e-7)
    if not len(a):
        return sparse.csr_matrix((h*w,size))
    pieces=count[a,j]
    along=(np.arange(pieces.sum())-np.repeat(np.cumsum(pieces)-pieces,pieces)+.5)/np.repeat(pieces,pieces)
    ids=np.repeat(a,pieces)
    k=np.repeat(j,pieces)
    p=(lines[ids,k]+step[ids,k]*along[:,None]+.5)/scale-.5
    mass=area[ids,k]
    point=np.floor(p).astype('i')
    split=p-point
    rows=[]
    cols=[]
    val=[]
    for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
        row=(point[:,1]+dy).clip(0,h-1)*w+(point[:,0]+dx).clip(0,w-1)
        weights=np.abs(1.-dx-split[:,0])*np.abs(1.-dy-split[:,1])
        rows.append(row)
        cols.append(ids)
        val.append(mass*weights)
    return sparse.coo_matrix((np.concatenate(val),(np.concatenate(rows),np.concatenate(cols))),
                      shape=(h*w,size)).tocsr()


def solve_radii(bands,prior,opts):
    """Robust bounded optimization with per-strand prior for invisible roots."""
    matrices=[]
    importance=[]
    observations=[]
    for b in bands:
        A=b['design'].tocsr()
        act=(b['weight']>1.e-7)&(np.diff(A.indptr)>0)
        if not act.any():
            continue
        matrices.append(A[act])
        importance.append(b['alpha']*b['weight'][act]/b['weight'][act].sum())
        observations.append(b['target'][act])
    if not matrices:
        raise ValueError('No samples in the visible groom')
    A=sparse.vstack(matrices,format='csr')
    t=np.concatenate(observations)
    w=np.concatenate(importance)
    alpha=opts['regularization']*np.asarray(A.multiply(A).T@w).mean()
    cut=opts['robust']
    def objective(x):
        residual=A@x-t
        cost=np.sqrt(1.+(residual/cut)**2)
        loss=cut*cut*(w@(cost-1.))+.5*alpha*np.sum((x-prior)**2)
        gradient=A.T@(w*residual/cost)+alpha*(x-prior)
        scale=1000.
        return loss*scale,gradient*scale
    result=minimize(objective,prior,method='L-BFGS-B',jac=True,bounds=[(.0,opts['upper'])]*len(prior),
                   options=dict(maxiter=opts['iterations'],ftol=1.e-11,gtol=1.e-7,maxcor=7))
    def metric(x):
        return np.average(abs(A@x-t),weights=w)
    if not np.isfinite(result.x).all():
        raise ValueError('Invalid strand radius solution')
    return result.x,dict(error_before=metric(prior),error_after=metric(result.x),objective=result.fun/1000.,
            constrained=len(t),iterations=result.nit,converged=bool(result.success),termination=str(result.message))


def optical_depth(background,covered,floor):
    return np.clip(np.log((background+floor)/(covered+floor)),0.,3.3)


def observe(parent,folder,view):
    path=folder/'without_strands.png'
    if not path.exists():
        blender('fibre isolation','probe_fibres',path,'brows','beard','scalp',file=parent/'portrait.blend',log=folder/'isolate.log')
    size=view['rgb'].shape[1::-1]
    before=load_rgb(parent/'matched.png',size)
    bare=load_rgb(path,size)
    luminance=lambda image:cv.cvtColor(image,cv.COLOR_RGB2GRAY)
    src=luminance(view['rgb'].astype('f')/255.)
    bg=luminance(bare)
    current=luminance(before)
    measured=optical_depth(bg,current,.039)
    desired=optical_depth(bg,src,.039)
    png(folder/'predicted_density.png',measured/1.45)
    png(folder/'observed_density.png',desired/1.45)
    return current,measured,desired


def geometry(parent):
    cam=restore(CP/'03_relief')[0].cameras[0]
    v,_,q,_=load_level(0,1)
    v+=np.load(parent/'delta.npy')
    tri=triangulate(q[:11144*4])
    depth,index,bary=rasterize(cam.project(v),tri,cam.depth(v),cam.w,cam.h,True)
    nrm=interpolate(recompute(v,q),tri,index,bary)
    return cam,depth,nrm


def block(image,px):
    h,w=image.shape
    h1,w1=int(np.ceil(h/px)),int(np.ceil(w/px))
    extended=np.pad(image,((0,h1*px-h),(0,w1*px-w)),mode='edge')
    return extended.reshape(h1,px,w1,px).mean((1,3)).ravel()


def calibrate(predicted,actual,trust):
    active=(predicted>.034)&(trust>.14)
    x,y=predicted[active],actual[active]
    if len(x)<10 or np.max(y)<.008:
        return .35
    w=trust[active]
    s=.51
    for _ in range(6):
        v=w/(1.+((s*x-y)/.103)**2)**.54
        s=np.sum(v*x*y)/np.maximum(1.e-6,np.sum(v*x*x))
    return float(np.clip(s,.074,1.18))


def optimize_region(lines,radii,known,mask,depth,cam,measured,desired,cfg):
    """Infer per-guide changes at three physical scales, keeping hidden guides at their priors."""
    xy=cam.project(lines)
    z=cam.depth(lines)
    visible=smooth((sample(depth,xy)+.114-z)/.235)
    visible*=sample(mask,xy)
    active=np.flatnonzero(visible.max(axis=1)>.027)
    if not len(active):
        return lines,radii,dict(count=0)
    basis=xy[active]
    widths=2.*radii[active]*cam.f/z[active]
    shadow=visible[active]
    existing=(active<known).astype(float)
    prior=existing+(1.-existing)*cfg['new_prior']
    targets=[]
    scales=[]
    for px,gain in cfg['scales']:
        A=footprint(basis,widths,shadow,mask.shape,px)
        prev=A@existing
        obs=block(measured,px)
        truth=block(desired,px)
        w=block(mask,px)
        scale=calibrate(prev,obs,w)
        # A measured image-space change is more reliable than a perfectly
        # linearized estimate for thick, glossy or already heavily clumped hair.
        alpha=cfg['appearance']
        target=np.clip(alpha*(truth-obs+scale*prev)+(1.-alpha)*truth,0.,2.1)
        scales.append(scale)
        targets.append(dict(design=A*scale,weight=w,target=target,alpha=gain))
    multipliers,result=solve_radii(targets,prior,cfg)
    multiplier=np.r_[np.ones(known),np.zeros(len(lines)-known)]
    multiplier[active]=multipliers
    retain=np.flatnonzero(multiplier>=cfg['reject'])
    r=radii[retain]*multiplier[retain,None]
    result.update(count=len(retain),visible=len(active),filtering=scales,
                  prior_fibres=known,kept_prior=int(np.count_nonzero(retain<known)),
                  admitted=int(np.count_nonzero(retain>=known)),
                  multiplier_percentiles=np.percentile(multipliers,[5,25,50,75,95]))
    return lines[retain],np.clip(r,.00043,cfg['limit_mm']),result


def layers(view):
    px=view['row']['face_width_px']/710.
    m=masks(view)
    region=sample_regions(view)
    brow=blur(inflate(m['brow'],11.*px),4.3*px)*(1.-inflate(m['frame'],1.8*px))
    lower=region['beard'].astype('f')
    stubble=blur(inflate(lower,42.*px),3.15*px)*(1.-inflate(m['lip'],4.7*px))*(1.-inflate(m['nostrils'],6.*px))
    Y=np.arange(len(lower))[:,None]
    lower=m['skin']*stubble*smooth((Y-view['pts'][2,1])/max(1.,27.*px))
    lower*=1.-smooth((Y-view['pts'][152,1])/(44.*px))
    return dict(brows=brow.astype('f'),beard=lower.astype('f'),scalp=blur(inflate(m['scalp'],12.*px),6.*px))


def proposal(parent,folder,cfg,view):
    """Determine local radius and density from Cycles with and without the groom. Add strands along measured ridges."""
    from .groom_evidence import brows,whiskers,crew,retime
    cv.setNumThreads(6)
    current,old_cover,desired=observe(parent,folder,view)
    masks_by_type=layers(view)
    params=read(ROOT/'configs/style.json')['densities']
    cam,depth,normals=geometry(parent)
    rng=np.random.default_rng(CONFIG['seed']+857)
    src=CP/cfg.get('hair_variant','07_groom')
    bindings=dict(np.load(parent/'bindings.npz'))
    out=folder/'strands'
    out.mkdir(exist_ok=True)
    manifest={}
    records={}
    style=cfg['groom']
    for group in read(src/'groom.json'):
        data=np.load(src/(group+'.npz'))
        raw=data['positions']
        radii=data['radii']
        pos=raw+bindings[group][:,None,:]
        original=len(pos)
        if group in ('brows','beard','scalp'):
            length_factor=style.get(group+'_length',1.)
            radii=radii*style.get(group+'_radius',1.)
            pos=pos[:,:1]+length_factor*(pos-pos[:,:1])
            style[group+'_radius']=1.
            style[group+'_length']=1.
            settings=params[group]
            if group=='scalp':
                pos,steering=crew(pos,view,cam,depth,rng,settings)
                records['growth_direction']=steering
            else:
                primitive=brows if group=='brows' else whiskers
                arm,strength=primitive(view,cam,depth,normals,rng,settings,current)
                if arm is not None:
                    h,r=arm
                    pos,radii=retime(pos,radii,h.shape[1])
                    pos=np.concatenate([pos,h])
                    radii=np.concatenate([radii,r])
                    png(folder/(group+'_signal.png'),strength/max(1.e-6,np.max(strength)))
            pos,radii,record=optimize_region(pos,radii,original,masks_by_type[group],depth,cam,old_cover,desired,settings)
            records[group]=record
        if not np.isfinite(pos).all() or np.min(radii)<=0:
            raise ValueError('Invalid calibrated fibre '+group)
        bindings[group]=np.zeros_like(pos[:,0])
        np.savez(out/(group+'.npz'),positions=pos.astype('f'),radii=radii.astype('f'))
        manifest[group]=dict(count=len(pos),mean_radius_mm=radii[:,0].mean(),
             length_mm=np.linalg.norm(np.diff(pos,axis=1),axis=2).sum(1).mean())
    np.savez(folder/'bindings.npz',**bindings)
    write(out/'groom.json',manifest)
    cfg.update(hair_variant=str(out.relative_to(CP)),quality=params['samples'])
    style.update(params['fibre'])
    style['specular'].update(params['specular'])
    return dict(fits=records,summary=manifest,options=params)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    source=view['rgb'].astype('f')/255.
    h,w=source.shape[:2]
    px=view['row']['face_width_px']/710.
    weights=layers(view)
    def band_score(current):
        y=cv.cvtColor(current,cv.COLOR_RGB2GRAY)
        v=cv.cvtColor(source,cv.COLOR_RGB2GRAY)
        diff=abs(y-v)
        b=abs((y-blur(y,2.3*px))-(v-blur(v,2.3*px)))
        result={}
        for key,mask in weights.items():
            intensity=np.average(np.minimum(diff,.28),weights=mask)
            lines=np.average(np.minimum(b,.18),weights=mask)
            result[key]=dict(mae=intensity,details=lines,combined=intensity+lines*.76)
        return result
    a,b=[band_score(load_rgb(p/'matched.png',(w,h))) for p in (parent,folder)]
    def score(stats):
        return sum(stats[k]['combined']*c for k,c in [('brows',.44),('beard',.38),('scalp',.18)])
    return score(b)<score(a),dict(previous=a,measured=b,aggregate=[score(a),score(b)])
