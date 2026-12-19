"""Fit regional light transport of short hairs from calibrated Cycles perturbations."""
import numpy as np
import cv2 as cv
from .common import CP,ROOT,read,write,digest
from .regions import smooth,blur
from .transport import LUMA
from .residual_series import spline
from .finesse import GuideFailure

OPT=read(ROOT/'configs/cuticle.json')


def style(base,active,lighting,grain,control):
    p,r,f=base
    length=p.shape[1]
    t=np.linspace(0.,1.,length)[None,:]
    # Avoid changing the embedded segment, even for oblique exits.
    valid=smooth((t-.312)/.255)
    u=active[:,None]*valid
    avg=smooth((r.max(1)-.012)/.039)
    exponent=control.get('exponent',0.)
    scale=(1.-abs(exponent))+abs(exponent)*(avg if exponent>=0. else 1.-avg)
    radius=control.get('radius',0.)*scale
    gauge=1.+u*(radius[:,None]-control.get('trim',0.)*smooth((t-.64)/.36))
    color=f*(1.-control.get('fade',0.)*active)
    strength=np.clip(control.get('tint',0.)*grain+control.get('light',0.)*lighting,0.,1.)
    color+=(1.-color)*active*strength
    # First four positions remain fixed. Later curvature changes attack the zig-zag appearance.
    straight=control.get('straight',0.)
    line=p[:,3:4]+(p[:,-1:]-p[:,3:4])*np.linspace(-3./(length-4.),1.,length)[None,:,None]
    adjusted=p+straight*(u*np.sin(t*np.pi))[:,:,None]*(line-p)
    return tuple(np.asarray(x,'f') for x in (adjusted,r*gauge,color))


def combine(base,exposures,w):
    if (w.shape!=(len(base[0]),len(exposures)) or not np.isfinite(w).all() or
            w.min()<-.000001 or w.sum(1).max()>1.000001):
        raise ValueError('Out of range cuticle mixture')
    result=[]
    for i,a in enumerate(base):
        field=np.array(a,'d')
        for j,variant in enumerate(exposures):
            if variant[i].shape!=a.shape:
                raise ValueError('Different strand count')
            field+=w[:,j].reshape((-1,)+(1,)*(a.ndim-1))*(variant[i]-a)
        result.append(field.astype('f'))
    return result


def channels(rgb,scale,opt=OPT):
    """Color, signed fibre contrast, local optical power and oriented fluctuations."""
    src=np.asarray(rgb,'f')
    luma=(src@LUMA).astype('f')
    xs=[.59*src,.72*blur(src,4.3*scale)]
    for k,radius in enumerate(opt['power']):
        detail=luma-blur(luma,radius*scale)
        power=np.sqrt(.000027+blur(detail**2,scale*(3.53+radius)))
        xs.extend([(.62 if k else .36)*detail,(1.98 if k==1 else 1.44)*power])
    gx,gy=(cv.Sobel(luma,cv.CV_32F,i,1-i,ksize=3,scale=.125) for i in (1,0))
    xs.extend([1.41*np.sqrt(.000018+blur(d*d,3.11*scale)) for d in (gx,gy)])
    return np.dstack(xs).astype('f')


def weights(points,size,spacing,coeffs):
    matrix,_=spline(points,size,spacing)
    value=np.maximum(0.,matrix@coeffs)
    return value/np.maximum(1.,value.sum(1,keepdims=True))


def coefficients(size,xy,probes,target,confidence,spacing,opt=OPT):
    """Estimate a nonnegative response field in overlapping B-spline neighborhoods."""
    from scipy.optimize import minimize
    B,shape=spline(xy,size,spacing)
    n=B.shape[1]
    count=probes.shape[2]
    E=np.asarray(probes,'d')
    coeff=np.asarray(confidence,'d')
    c=opt['clamp']
    energy=max(1e-8,np.sum(E*E*coeff[:,None,None])/(n*count))
    def cost(value):
        x=value.reshape((n,count))
        residue=np.einsum('ijk,ik->ij',E,B@x)-target
        weight=c/np.hypot(c,residue)
        f=np.sum((c*c)*(1./weight-1.)*coeff[:,None])
        g=B.T@np.einsum('ijk,ij->ik',E,weight*residue*coeff[:,None])
        mu=energy*opt['regularizer']
        f+=.5*mu*np.sum(x*x)
        g+=mu*x
        exceed=np.maximum(.0,x.sum(1)-1.)
        f+=8.*energy*exceed@exceed
        g+=16.*energy*exceed[:,None]
        grid=x.reshape(*shape,count)
        gradient=g.reshape(grid.shape)
        for axis in [0,1]:
            D=np.diff(grid,axis=axis)
            v=energy*opt['laplace']
            f+=.5*v*np.sum(D*D)
            hops=np.moveaxis(gradient,axis,0)
            dv=np.moveaxis(D,axis,0)
            hops[:-1]-=v*dv
            hops[1:]+=v*dv
        return f,g.ravel()
    zero=np.zeros(n*count)
    solution=minimize(cost,zero,jac=True,method='L-BFGS-B',bounds=[(0.,1.)]*len(zero),
              options=dict(maxiter=opt['iterations'],ftol=1e-10,gtol=1e-7))
    x=solution.x.reshape(n,count)
    x/=np.maximum(1.,x.sum(1,keepdims=True))
    return x,dict(loss_initial=cost(zero)[0],loss_final=cost(x.ravel())[0],
             steps=solution.nit,reason=solution.message,rows=len(target),shape=shape)


def prepare(parent,view,folder,opt=OPT):
    from .filament_fit import highlights,decision_mask
    from .coverage import read_hair
    from .groom_fit import silver_fraction
    from .camera import Camera
    from .raster import sample
    from .whisker_field import territories
    from .whisker import face_grid
    folder.mkdir(exist_ok=True,parents=True)
    cfg=read(parent/'params.json')
    style0=cfg['optical_scene']['filament']['beard']
    p,r=read_hair(parent,'beard')
    pigment=np.load(CP/style0['file'])
    if digest(CP/style0['file'])!=style0['sha'] or len(pigment)!=len(p):
        raise ValueError('Inconsistent pigmentation')
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    xy=cam.project(p)
    scale,x,y=face_grid(view)
    region=decision_mask(view,'beard')
    ann=view['ann']
    if 'lip_upper' in ann and 'alar' in ann:
        bands=territories(region.shape,ann['lip_upper'],ann['alar'],scale)
        region=np.maximum(region,bands['body'])
    width,height=view['rgb'].shape[1::-1]
    point=xy[:,3:].mean(1)
    occupied=np.zeros((height,width),'f')
    for yy in xy[:,2::2].reshape(-1,2):
        a,b=np.rint(yy).astype(int)
        if 0<=a<width and 0<=b<height:
            occupied[b,a]=1.
    support=smooth(blur(occupied,2.15*scale)/.046)
    region*=support
    use=region>.004
    if not use.any():
        raise GuideFailure('No visible stubble')
    row,col=np.nonzero(use)
    a,b,c,d=max(0,col.min()-11),max(0,row.min()-11),min(width,col.max()+12),min(height,row.max()+12)
    response,axes=highlights(view['rgb'].astype('f')/255.@LUMA,region,scale)
    lighting=silver_fraction(response,axes,xy,*opt['brightness_votes'])
    active=sample(region.astype('f'),xy[:,2:]).max(1)
    if (active>.51).sum()<opt['min_guide_count']:
        raise GuideFailure('Sparse stubble support')
    rng=np.random.default_rng(opt['seed'])
    grain=np.clip(rng.lognormal(-.18,.53,len(active)),.36,1.7)
    data=folder/'visible.npz'
    np.savez_compressed(data,weight=region[b:d,a:c].astype('f'),position=point-[a,b],
                        active=active,brightness=lighting,grain=grain)
    rows=[dict(index=0)]
    controls=dict(brightness=cfg['groom']['beard_brightness'],specular=cfg['groom']['specular']['beard'],
                  roughness=style0['roughness'],scatter=style0['scatter'])
    for j,control in enumerate(opt['controls'],1):
        q,g,f=style((p,r,pigment),active,lighting,grain,control)
        dest=folder/('%02d.npz'%j)
        np.savez(dest,p=q,r=g,pigment=f)
        rows.append(dict(index=j,style=controls,parameters=control,probes_sha=digest(dest)))
    request=dict(wh=[width,height],box=[a,b,c,d],sha=digest(parent/'portrait.blend'),
        cfg=dict(**opt,beard=dict(pigment=style0['pigment'])),region='beard',steps=rows,
        visibility=digest(data),guides=int(np.sum(active>.51)))
    write(folder/'request.json',request)
    return request


def capture(parent,view,folder,opt=OPT):
    from .runtime import blender
    request=folder/'request.json'
    if not request.exists():
        prepare(parent,view,folder,opt)
    info=read(request)
    if digest(parent/'portrait.blend')!=info['sha'] or digest(folder/'visible.npz')!=info['visibility']:
        raise ValueError('Probe geometry was changed')
    path=folder/'status.json'
    if not path.is_file() or read(path)['sha']!=digest(request):
        blender('stubble transport','probe_groom',folder,file=parent/'portrait.blend',log=folder/'gauge.log')
    if [digest(folder/('%02d.png'%u['index'])) for u in info['steps']]!=read(path)['hashes']:
        raise ValueError('Partial perturbation')
    return info


def material(folder,view,opt=OPT):
    row=read(folder/'request.json')
    a,b,c,d=row['box']
    scale=view['row']['face_width_px']/710.
    spacing=opt['spacing']*scale
    with np.load(folder/'visible.npz') as arr:
        weight=arr['weight']
        pos=arr['position']
        active=arr['active']
    observed=view['rgb'][b:d,a:c].astype('f')/255.
    y,x=np.ogrid[:d-b,:c-a]
    block=max(3,round(opt['training_tile']*scale))
    held=((x//block+2*(y//block))%5==3)
    return row,observed,(c-a,d-b),spacing,weight,held,pos,active,scale


def strength(ref,measurement,w,opt):
    r=(measurement-ref).astype('d')
    c=opt['clamp']
    return float(np.sum(w[:,None]*(np.hypot(c,r)-c))/w.sum())


def solve(folder,view,opt=OPT):
    from .feedback import load_rgb
    row,observed,size,spacing,weight,held,pos,active,scale=material(folder,view,opt)
    a,b,c,d=row['box']
    pts=np.array(np.where(weight>.12)[::-1]).T
    use=pts[:,1],pts[:,0]
    train=~held[use]
    goal=channels(observed,scale,opt)[use]
    arrays=[]
    for q in row['steps']:
        rgb=load_rgb(folder/('%02d.png'%q['index']),row['wh'])[b:d,a:c]
        arrays.append(channels(rgb,scale,opt)[use])
    baseline=arrays[0]
    j=np.stack(arrays[1:],axis=2)-baseline[:,:,None]
    confidence=weight[use]
    take=np.where(train)[0]
    rng=np.random.default_rng(opt['seed'])
    sub=rng.choice(take,min(len(take),32000),replace=False)
    fit,summary=coefficients(size,pts[sub],j[sub],goal[sub]-baseline[sub],confidence[sub],spacing,opt)
    predicted=baseline+np.einsum('ijk,ik->ij',j,weights(pts,size,spacing,fit))
    screen=np.clip(pos,[0.,0.],np.array(size)-1.)
    mixing=weights(screen,size,spacing,fit)
    mixing[active<=.004]=0.
    def record(img):
        return [strength(goal,img,confidence*t,opt) for t in [train,~train]]
    logs=[record(z) for z in [*arrays,predicted]]
    estimated=1.-logs[-1][1]/logs[0][1]
    np.savez_compressed(folder/'regional.npz',controls=fit,mix=mixing)
    stats=dict(losses_train_held=logs,solver=summary,estimated_held_gain=estimated,
             mixture=np.sum(mixing,axis=0),active=int(np.sum(mixing.max(1)>.08)),
             evaluation='Baseline and real Cycles optical perturbations, followed by a local linear prediction. The next pass checks it with an independent render.')
    write(folder/'regional.json',stats)
    return stats


def apply(parent,folder,cfg,probe,opt=OPT):
    from .coverage import read_hair
    from .anchor import Contact
    from .lash_fit import revise
    from .stubble import contacts,conflicts,OPT as stubble
    info=read(probe/'request.json')
    pigment=cfg['optical_scene']['filament']['beard']
    base=(*read_hair(parent,'beard'),np.load(CP/pigment['file']))
    variants=[]
    for row in info['steps'][1:]:
        path=probe/('%02d.npz'%row['index'])
        if digest(path)!=row['probes_sha']:
            raise ValueError('Unexpected probe geometry')
        with np.load(path) as values:
            variants.append((values['p'],values['r'],values['pigment']))
    with np.load(probe/'regional.npz') as weights_:
        result=combine(base,variants,weights_['mix'])
    skin=Contact.surface(CP/cfg['material']['bake_dir'])
    before=contacts(base[0],base[1],skin)
    after=contacts(result[0],result[1],skin)
    # Reject a guide change where it creates additional hidden crossings.
    d,_=skin.distance(result[0])
    retry=(np.diff(d>0.,axis=1).sum(1)>1)|(np.linalg.norm(after['xyz']-before['xyz'],axis=1)>.003)
    for a,b in zip(base,result):
        b[retry]=a[retry]
    after=contacts(result[0],result[1],skin)
    audit=[conflicts(c,stubble)[0] for c in [before,after]]
    if after['repeat']>before['repeat'] or audit[1]['collisions']>audit[0]['collisions']:
        raise GuideFailure('Projection would create additional root intersections')
    path=folder/'cuticle.npy'
    np.save(path,result[2])
    pigment.update(file=str(path.relative_to(CP)),sha=digest(path))
    def edit(key,v,r):
        return (result[0],result[1],audit) if key=='beard' else (v,r,None)
    revised=revise(parent,folder,cfg,edit)
    cfg['quality']=opt['samples']
    return dict(checks=revised['diagnostics'],reverted=int(retry.sum()),
             mean_pigment_shift=np.mean(result[2]-base[2]),diameter_adjustment_um=
               np.percentile((result[1]-base[1])*2.e3,[0,1,50,99,100]))


def proposal(parent,folder,cfg,view):
    """Fit local optical response of stubble and pale whiskers. Use eight genuine Cycles perturbations of pigment, diameter, taper and bend. Preserve the individual insertions."""
    cv.setNumThreads(5)
    probe=folder/'bracket'
    rec=capture(parent,view,probe)
    summary=solve(probe,view)
    if summary['estimated_held_gain']<OPT['min_gain']:
        raise GuideFailure('Blocked photometry shows no reliable gain')
    audit=apply(parent,folder,cfg,probe)
    return dict(method=summary,selected=audit,probes=rec)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .stubble import compare
    ok,initial=compare(parent,folder,before,after,OPT)
    view=selected()[0]
    data,src,size,spacing,weight,held,_,_,scale=material(folder/'bracket',view)
    a,b,c,d=data['box']
    y,x=np.ogrid[:d-b,:c-a]
    low=view['pts'][13,1]-b
    high=view['pts'][17,1]-b
    regions=dict(full=weight,held=weight*held,upper=weight*(y<low),lower=weight*(y>=high))
    imgs=[load_rgb(p/'matched.png',data['wh'])[b:d,a:c] for p in [parent,folder]]
    target=channels(src,scale).reshape(weight.size,-1)
    values=[channels(img,scale).reshape(target.shape) for img in imgs]
    scores={k:[strength(target,v,w.ravel(),OPT) for v in values] for k,w in regions.items() if w.sum()>64.}
    gain=1.-scores['held'][1]/scores['held'][0]
    accept=(ok and gain>0. and scores['full'][1]<scores['full'][0] and
            all(y<=x*OPT['max_cost_ratio'] for x,y in scores.values()))
    return accept,dict(loss=scores,held_gain=gain,**initial)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .feedback import WORK
    parent=WORK/read(WORK/'ostia.json')['best']
    data=read(parent/'params.json')
    reason='' if 'beard' in data['optical_scene'].get('filament',{}) else 'No whisker registration'
    search(sys.modules[__name__],'ostia','whisker_response','p121_fibres','face front left45 right45',reason,
           errors=(GuideFailure,))
