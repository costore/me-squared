"""Estimate local shape derivatives from paired, submillimetre deformations in Cycles.

The camera projection is fixed at every vertex. A local transport model estimates the
response of a quad to its two diagonal slopes, and must predict two unseen renders.
"""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
import cv2 as cv
from scipy import sparse
from scipy.sparse.linalg import spsolve
from .common import ROOT,CP,read,write,digest
from .regions import smooth,blur,masks,inflate
from .transport import LUMA
from .raster import sample,rasterize
from .face_model import triangulate
from .feedback import load_rgb
from .bake import recompute,check_normals


def design(xy,support,px,maximum,periods):
    xy=np.asarray(xy,dtype='d')/px
    modes=[]
    for angle,length in zip((0.,90.,46.,136.),np.repeat(periods,2)):
        theta=np.deg2rad(angle)
        phase=xy@np.array([np.cos(theta),np.sin(theta)])*(2*np.pi/length)
        modes.extend([np.sin(phase),np.cos(phase)])
    # Two independent probe directions and wavelengths, for out-of-stencil checks.
    for angle,scale,shift in [(.333,1.175,.117),(-.999,.805,1.155)]:
        phase=xy@np.array([np.cos(angle),np.sin(angle)])*(2.*np.pi/(np.mean(periods)*scale))
        modes.append(np.sin(phase+shift))
    return np.column_stack(modes)*support[:,None]*maximum


def slope(heights,q):
    a,b,c,d=q.T
    return np.stack([heights[a]-heights[c],heights[b]-heights[d]],axis=2)


def fit_rows(probes,q,differences,ridge):
    """Robust, independent two-parameter calibrations on the actual quad stencil."""
    n=len(q)
    g=slope(probes,q)
    design=g[:,:-2]
    fit=differences[:,:-2]
    train=np.swapaxes(design,1,2)
    A=train@design
    support=np.trace(A,axis1=1,axis2=2)
    bound=(ridge+.0037*support)[:,None,None]
    H=A+bound*np.eye(2)
    parameters=np.linalg.solve(H,train@fit[:,:,None])
    # A second solve downweights a single displaced shadow or a noisy path.
    delta=(design@parameters)[:,:,0]-fit
    robust=1./np.hypot(1.,delta/.021)
    train=robust[:,None,:]*train
    H=train@design+bound*np.eye(2)
    parameters=np.linalg.solve(H,train@fit[:,:,None])[:,:,0]
    predicted=np.einsum('ijk,ik->ij',g,parameters)
    train_err=np.mean((predicted[:,:-2]-fit)**2,axis=1)
    energy=np.mean(fit*fit,axis=1)
    control=differences[:,-2:]
    held_err=np.mean((predicted[:,-2:]-control)**2,axis=1)
    held_energy=np.mean(control*control,axis=1)
    relative=np.sqrt((train_err*.48+held_err*.52)/(.000003+energy*.48+held_energy*.52))
    valid=(relative<.68)&(support>.0016)&(energy>.000011)&(held_err<.57*held_energy+.089*energy)
    valid&=np.sum(predicted[:,-2:]*control,axis=1)>0.
    w=np.concatenate([parameters,-parameters],axis=1)
    J=sparse.coo_matrix((w.ravel(),(np.repeat(np.arange(n),4),q.ravel())),shape=(n,len(probes))).tocsr()
    return J,dict(valid=valid,relative=relative,variance=energy,held_signal=held_energy,
                held_error=held_err,estimate=parameters)


def filtered_luminance(image,scale,confidence,px):
    # Normalise only over support. Held photo pixels never enter a training residual.
    luminance=np.log(.073+np.maximum(image@LUMA,.0))
    den=blur(confidence,scale*px)
    return blur(luminance*confidence,scale*px)/np.maximum(.00001,den)


def radiometric_target(target,render,confidence,px):
    difference=np.log((target@LUMA+.073)/(render@LUMA+.073))
    difference=.43*np.tanh(difference/.43)
    def kernel(s):
        return blur(difference*confidence,px*s)/np.maximum(.000001,blur(confidence,px*s))
    # The high band is noisy and well below the cage sampling rate. Very low
    # frequencies are ambiguous with incident illumination and pigment.
    return (.78*kernel(2.65)+.22*kernel(6.63)-.88*kernel(21.32))*confidence


def recover(v,q,free,J,goal,weight,opt):
    active=free>.019
    if active.sum()<24 or weight.sum()<8.:
        raise ValueError('Too little calibrated shape evidence')
    ids=np.flatnonzero(active)
    pairs=np.stack([q.ravel(),np.roll(q,-1,axis=1).ravel()],1)
    e=np.unique(np.sort(pairs[active[pairs].any(axis=1)],axis=1),axis=0)
    length=np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1)
    b=np.tile(np.array([[1.,-1.]]),(len(e),1))/np.clip(length[:,None],.417,4.12)
    G=sparse.csr_matrix((b.ravel(),e.ravel(),2*np.arange(len(e)+1)),shape=(len(e),len(v)))
    E=G[:,ids]
    L=G.T@E
    A=J[:,ids]
    fixed=sparse.diags((opt['stiff']+.28*(1.-free[ids])**2)**2)
    regular=fixed+opt['rigid']**2*(E.T@E)+opt['curve']**2*(L.T@L)
    robust=np.ones(len(q))
    for _ in range(opt['iterations']):
        w=weight*robust
        d=A.T@sparse.diags(w)
        sol=spsolve((d@A+regular).tocsc(),d@goal)
        robust=1./np.hypot(1.,(A@sol-goal)/opt['cut'])
    if not np.isfinite(sol).all():
        raise ValueError('Ill conditioned depth solve')
    limit=opt['limit_mm']
    delta=np.zeros(len(v))
    delta[ids]=limit*np.tanh(sol*opt['gain']/limit)
    rms=lambda z:np.sqrt(np.average(z*z,weights=weight))
    stats=dict(active=len(ids),median_mm=np.median(abs(delta[ids])),peak_mm=abs(delta).max(),
            original_rms=rms(goal),estimated_rms=rms(goal-J@delta),
            change_mm=np.percentile(delta[ids],[.5,1,10,50,90,99,99.5]))
    return delta,stats


def protected_support(parts,seam,cast,px):
    occulted=np.maximum.reduce([parts[k] for k in ('brow','frame','nostrils','eyes','scalp')])
    forbidden=np.maximum.reduce([inflate(occulted,5.8*px),inflate(seam,4.7*px),cast])
    guard=np.maximum(forbidden,blur(forbidden,3.33*px))
    return np.clip((1.-guard)*np.maximum(parts['skin'],parts['lip']),0.,1.)


def setup(view,parent,opt):
    from .reconstruct_face import restore
    from .generate_textures import load_level
    from .evaluate import sample_regions
    from .reflectance import protected
    from .lip_contour import contour
    base,_,q,_=load_level(0,1)
    v=base+np.load(parent/'delta.npy')
    camera=restore(CP/'03_relief')[0].cameras[0]
    depth=camera.depth(v)
    xy=camera.project(v)
    n=recompute(v,q)
    delta=camera.origin-v
    cosine=(delta*n).sum(1)/np.linalg.norm(delta,axis=1)
    exterior=q[:11144*4]
    screen=rasterize(xy,triangulate(exterior),depth,camera.w,camera.h,True)[0]
    visible=smooth((.834-abs(sample(screen,xy)-depth))/.73)*smooth((cosine-.275)/.38)
    x,y,z=v.T
    anterior=smooth((z-53.)/29.)*smooth((66.-abs(x))/16.)*smooth((107.-y)/17.)*smooth((y+63.)/15.)
    px=view['row']['face_width_px']/710.
    rows=sample_regions(view)
    contact=np.zeros_like(screen)
    a,b=contour(view)
    cv.polylines(contact,[np.rint(np.c_[a,b]).astype('i')],False,1.,max(2,int(round(2.3*px))))
    evidence=protected_support(masks(view),contact,protected(view).astype('f'),px)
    # Do not push through the tarsal plate, nostril walls or lip contacts.
    seal=1.-inflate(contact,7.31*px)
    thin=smooth((19.7-abs(abs(x)-32.))/4.3)*smooth((6.51-abs(y-34.))/3.6)
    nose=smooth((13.8-abs(abs(x)-12.))/5.1)*smooth((6.3-abs(y+1.))/3.1)
    exclusion=(1.-thin)*(1.-nose)*sample(seal,xy)
    direct=evidence*seal
    physical=visible*anterior*exclusion
    quality=sample(blur(direct,3.37*px),xy)
    libre=physical*quality*(1.-.58*sample(blur(rows['beard'].astype('f'),7.2*px),xy))
    envelope=physical*sample(blur(direct,4.72*px),xy)
    p=design(xy,envelope,px,opt['probe_height_mm'],opt['periods'])
    rays=-delta/depth[:,None]
    variations=(p.T[:,:,None]*rays[None,:]).astype('f')
    if any(check_normals(v,v+sign*move,q) for sign in [1.,-1.] for move in variations):
        raise ValueError('Unsafe local depth derivative')
    return dict(base=base,v=v,q=q,faces=exterior,probes=p,xy=xy,rays=rays,vertex=libre,support=direct,
             camera=camera,variations=variations,px=px,regions=rows)


def capture(parent,dest,opt,modes):
    from .runtime import blender
    dest.mkdir(parents=True,exist_ok=True)
    target=dest/'steps.npy'
    if not target.is_file():
        tmp=dest/'steps.working.npy'
        np.save(tmp,modes)
        tmp.replace(target)
    if not np.array_equal(np.load(target),modes):
        raise ValueError('Perturbations changed since rendering began')
    spec=dict(scene=digest(parent/'portrait.blend'),experiment=digest(target),settings=opt)
    inp=dest/'setup.json'
    if inp.exists() and read(inp)!=spec:
        raise ValueError('Material or illumination changed during measurement')
    write(inp,spec)
    end=dest/'verified.json'
    if not end.is_file() or any(not (dest/('%02d.exr'%i)).is_file() for i in range(len(modes)*2)):
        blender('shape-transport','probe_shape',dest,file=parent/'portrait.blend',log=dest/'study.log')
    result=read(end)
    if not result['restored'] or result['study']!=digest(inp) or result['count']!=2*len(modes):
        raise ValueError('The geometry calibration is incomplete')


def responses(cfg,dest,geo,opt):
    from .practicals import to_display
    camera=geo['camera']
    centers=camera.project(geo['v'][geo['faces']].mean(1)).astype('f')
    data=cfg['camera']
    stamp=digest(dest/'setup.json')
    def sample_probe(i):
        file=dest/('%02d.exr'%i)
        info=read(file.with_suffix('.json'))
        if info['study']!=stamp or info['image']!=digest(file):
            raise ValueError('Inconsistent probe file')
        raw=cv.imread(str(file),cv.IMREAD_UNCHANGED)
        if raw is None or raw.ndim!=3 or not np.isfinite(raw).all():
            raise ValueError('Invalid measured image')
        h,w=raw.shape[:2]
        fields=to_display(np.ascontiguousarray(raw[:,:,:3][:,:,::-1],dtype='f'),data['gamma'],data['exposure'])
        sample_xy=(centers+.5)*[w/camera.w,h/camera.h]-.5
        log=np.log(.073+fields@LUMA)
        return sample(blur(log,geo['px']*opt['radius']*w/camera.w),sample_xy)
    return np.stack([.5*(sample_probe(i)-sample_probe(i+1)) for i in range(0,20,2)],1)


def tiles(shape,size):
    y,x=np.ogrid[:shape[0],:shape[1]]
    return (x//size+2*(y//size))%7==3


def consistency(view,geo,opt,training,response,calib):
    support=geo['vertex']
    cam=geo['camera']
    pos=cam.project(geo['v'][geo['faces']].mean(1))
    visible=support[geo['faces']].mean(1)
    rows={}
    used=np.zeros(len(pos))
    for name,weight in opt['regions'].items():
        active=(sample(geo['regions'][name].astype('f'),pos)>.54)&(visible>.24)
        ok=active&calib['valid']
        if ok.sum()<6:
            continue
        zoom=np.sqrt(calib['held_error'][ok].sum()/max(1.e-8,calib['held_signal'][ok].sum()))
        y=calib['held_signal'][active]
        reference=np.sqrt(calib['held_error'][active].sum()/max(1.e-8,y.sum()))
        trusted=bool(zoom<.77 and reference<1.3)
        rows[name]=dict(supported=int(active.sum()),passed=int(ok.sum()),rms_ratio=reference,
                        trusted_rms_ratio=zoom,trusted=trusted)
        if trusted:
            used[ok]=np.maximum(used[ok],weight)
    weight=used*visible*sample(training,pos)*smooth((.82-calib['relative'])/.465)
    return pos,weight,rows


class RejectShape(ValueError):
    """An estimated surface tangent was not repeatable, or contact checks failed."""


def reconstruction(parent,folder,cfg,view,opt):
    from .correct_surface import section_stats,lip_section
    from .generate_textures import png
    geo=setup(view,parent,opt)
    dest=folder/'response'
    capture(parent,dest,opt,geo['variations'])
    response=responses(cfg,dest,geo,opt)
    J,calib=fit_rows(geo['probes'],geo['faces'],response,opt['ridge'])
    photo=view['rgb'].astype('f')/255.
    match=load_rgb(parent/'matched.png',photo.shape[1::-1])
    held=tiles(geo['support'].shape,opt['held_block'])
    training=geo['support'].astype('f')*(~held)
    pos,weight,regions=consistency(view,geo,opt,training,response,calib)
    goal=sample(radiometric_target(photo,match,training,geo['px']),pos)
    raw=geo['v']
    support=geo['vertex']
    write(folder/'calibration.json',dict(regions=regions,observations=int((weight>.12).sum())))
    if (weight>.12).sum()<94:
        raise RejectShape('No consistent shape derivatives on independent controls')
    move,stats=recover(raw,geo['faces'],support,J,goal,weight,opt['solver'])
    v=geo['v']
    q=geo['q']
    cam=geo['camera']
    amount=1.
    while amount>.115:
        hypothesis=(raw+geo['rays']*(move*amount)[:,None]).astype('f')
        if not check_normals(v,hypothesis,q):
            profile=section_stats(lip_section(hypothesis,recompute(hypothesis,q),q))
            if .004<profile['minimum'] and profile['maximum']<.151:
                break
        amount*=.62
    else:
        raise RejectShape('No collision-free step within the trusted interval')
    stats.update(amount=amount,contact=profile,projection_mae_px=np.mean(abs(cam.project(hypothesis)-geo['xy'])),
                 projection_max_px=np.max(abs(cam.project(hypothesis)-geo['xy'])))
    result=dict(fit=stats,regions=regions,options=opt,
             evidence='Limits on visibility, angle and local prediction error under two independent Cycles pose variations. Held tiles are withheld only from this step.')
    np.savez(folder/'fit.npz',**calib,probes=response,prediction=(J@move)*amount,weight=weight,held=held,
             target=goal,centers=pos,projection=geo['xy'],movement_mm=move*amount,hypothesis=hypothesis,
             support=geo['support'].astype('f'))
    # Diagnostic visualisation lives outside the scene.
    image=(.55*photo+.32)
    colors=np.stack([.49+move*2.4,np.maximum(0.,.77-abs(move)*3.05),.49-move*2.4],1)
    for xy,color in zip(geo['xy'][support>.063],colors[support>.063]):
        cv.circle(image,np.rint(xy).astype('i'),2,color.tolist(),-1,cv.LINE_AA)
    png(folder/'depth_change.png',np.clip(image,0.,1.))
    write(folder/'fit.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Render ten positive/negative pairs of real camera-ray perturbations. Recover measured local sensitivities to surface slopes, solve a robust regularised depth correction and re-bake the high mesh."""
    from .nasal import register_surface
    from .anchor import proposal as seat
    from .generate_textures import load_level
    cv.setNumThreads(6)
    opt=read(ROOT/'configs/measured-depth.json')
    if not (folder/'fit.json').is_file():
        reconstruction(parent,folder,cfg,view,opt)
    record=read(folder/'fit.json')
    with np.load(folder/'fit.npz') as data:
        new=data['hypothesis']
    base=load_level(0,1)[0]
    stats=register_surface(parent,folder,cfg,base,new,view)
    groom=seat(folder,folder,cfg,view)
    for item in groom['diagnostics'].values():
        if item['after']['unattached'] or item['after']['submerged_tips']:
            raise ValueError('The displacement estimate has detached hair')
    cfg['quality']=opt['samples']
    return dict(calibration=record,surface=stats,groom=groom)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency as colors
    from .evaluate import sample_regions
    view=selected()[0]
    photo=view['rgb'].astype('f')/255.
    px=view['row']['face_width_px']/710.
    with np.load(folder/'fit.npz') as data:
        held,support=data['held'],data['support']
    parts=sample_regions(view)
    scores=read(folder/'fit.json')['regions']
    active=[k for k,v in scores.items() if v['trusted'] and (parts[k]*held*support).sum()>64.]
    def relative(image):
        err=radiometric_target(photo,image,support,px)
        return dict((k,np.sqrt(np.average(err**2,weights=held*support*parts[k]))) for k in active)
    vals=[relative(load_rgb(p/'matched.png',photo.shape[1::-1])) for p in (parent,folder)]
    if not active:
        return False,dict(reason='No independent tiles in this observation set')
    a,b=[np.mean(list(d.values())) for d in vals]
    out=colors(parent,folder,before,after,active)
    return bool(b<a and out['dino'][1]<out['dino'][0]*1.018),dict(held_band_rms=vals,
                  mean=[a,b],**out)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    search(sys.modules[__name__],'dermis','slopes','p76_depth','bare_face face skin front left45 right45',
           errors=(RejectShape,))
