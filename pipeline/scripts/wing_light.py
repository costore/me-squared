"""Signed Cycles measurements of alar cartilage and tip shape on the fitted subject."""
import numpy as np
import cv2 as cv
from scipy.optimize import minimize
from .common import CP,ROOT,read,write,digest
from .feedback import load_rgb,WORK
from .regions import blur,smooth
from .transport import LUMA

OPT=read(ROOT/'configs/wing-light.json')
SOURCE=CP/'23_alar'


def fields(v,ray,opt):
    """Smooth local changes in mm in the face's fitted axes. Depth is along a camera ray."""
    x,y,z=v.T
    overall=smooth((z-94.)/8.)*smooth((y+11.5)/5.7)*smooth((29.-y)/11.)*smooth((30.-abs(x))/6.)
    names=[]
    modes=[]
    for label,side,m in [('left',1.,opt['modes']),('right',-1.,opt['modes']),('tip',0.,opt['center'])]:
        gate=overall if not side else overall*smooth((side*x-1.9)/4.78)
        sign=side or 1.
        for name,(cx,cy,cz,sx,sy,sz,dx,dy,dz) in m.items():
            rel=((sign*x-cx)/sx)**2+((y-cy)/sy)**2+((z-cz)/sz)**2
            # Compact tails keep neighboring landmarks and all eye surfaces unchanged.
            profile=gate*np.exp(-rel)*smooth((6.59-rel)/3.1)
            d=profile[:,None]*(ray*dz+[sign*dx,dy,0.])
            names.append(label+'.'+name)
            modes.append(d)
    return names,np.array(modes,'f')


def design(m,opt):
    rng=np.random.default_rng(opt['seed'])
    pair=np.eye(m)*opt['probe']
    controls=rng.choice([0.,1.,-1.],size=(opt['controls'],m),p=[.2,.4,.4])
    return np.vstack((np.zeros(m),np.stack([pair,-pair],1).reshape(-1,m),controls*opt['probe']*.326))


def infer(J,d,w,opt):
    if np.sum(w)<=0 or not np.isfinite(J).all() or not np.isfinite(d).all():
        raise ValueError('No supported motion')
    w=w/w.sum()
    J=np.ascontiguousarray(J,'d')
    k=opt['clip']
    reg=opt['regular']
    def cost(x):
        r=J@x-d
        denom=np.hypot(r,k)
        value=k*(w@(denom-k))+.5*reg*(x@x)
        grad=J.T@(w*r*k/denom)+reg*x
        return value*1.e5,grad*1.e5
    start=np.zeros(J.shape[1])
    result=minimize(cost,start,bounds=[(-opt['limit'],opt['limit'])]*len(start),
                    method='L-BFGS-B',jac=True,options=dict(ftol=1.e-12,gtol=1.e-7,maxiter=200))
    if not np.isfinite(result.x).all() or result.fun>cost(start)[0]+1.e-7:
        raise ValueError('Invalid shape proposal')
    return result.x,dict(cost=result.fun/1.e5,initial=cost(start)[0]/1.e5,
               iterations=result.nit,converged=bool(result.success))


def strength(estimate,measurement,w):
    t=lambda x:np.sqrt(np.average(x*x,weights=w))
    return dict(expected=t(estimate),observed=t(measurement),
          relative=t(estimate-measurement)/max(1.e-7,t(measurement)),
          correlation=np.average(estimate*measurement,weights=w)/max(1.e-10,t(estimate)*t(measurement)))


def rank(rows,opt):
    safe=lambda r:all(r[key]<rows[0][key]+opt['guard'][key] for key in ('edge','shape'))
    pool=[i for i,r in enumerate(rows) if i and safe(r)]
    if not pool:
        return 0
    return min(pool,key=lambda i:rows[i]['loss']+.0014*rows[i]['edge']+.0017*rows[i]['shape'])


def geometry(parent,opt):
    from .generate_textures import load_level
    from .reconstruct_face import restore
    cam=restore(CP/'03_relief')[0].cameras[0]
    v,_,q,_=load_level(0,1)
    current=v+np.load(parent/'delta.npy')
    ray=cam.origin-current
    ray/=np.linalg.norm(ray,axis=1,keepdims=True)
    names,modes=fields(current,ray,opt)
    return names,modes,current,v,q


def site(view,opt):
    points=np.vstack(view['ann']['nostrils'])
    h,w=view['rgb'].shape[:2]
    cx,cy=points.mean(0)
    px=view['row']['face_width_px']/710.
    a,b,c,d=np.rint([cx,cy,cx,cy]+np.array(opt['extent'])*px).astype('i')
    return [max(0,int(a)),max(0,int(b)),min(w,int(c)),min(h,int(d))]


def safety(base,v,q,modes,coefficients,opt):
    from .bake import check_normals
    delta=np.tensordot(np.asarray(coefficients,'f'),modes,axes=(0,0))
    maximum=np.linalg.norm(delta,axis=-1).max()
    amount=min(1.,opt['step_limit']/max(.001,maximum))
    while amount>.075:
        proposed=v+delta*amount
        if not check_normals(v,proposed,q) and not check_normals(base,proposed,q):
            return delta*amount,amount
        amount*=.74
    raise ValueError('No safe shape step for this registered surface')


def render(parent,folder,view,modes,coefficients,kind,opt):
    from .runtime import blender
    folder.mkdir(exist_ok=True,parents=True)
    plan=folder/'spec.json'
    series=folder/'delta.npy'
    if not series.exists():
        np.save(series,np.einsum('ki,ivd->kvd',np.asarray(coefficients,'f'),modes))
    cfg=dict(vertices=digest(parent/'delta.npy'),scene=digest(parent/'portrait.blend'),
        steps=coefficients.tolist(),seed=opt['seed']+int(kind=='validation'),
        shift=digest(series),probe=kind,samples=opt['confirm_samples' if kind=='validation' else 'probe_samples'],
        box=site(view,opt),wh=list(view['rgb'].shape[1::-1]))
    if plan.exists() and cfg!=read(plan):
        raise ValueError('Different local motion study')
    write(plan,cfg)
    record=folder/'status.json'
    images=[folder/f'{i:03d}.png' for i in range(len(coefficients))]
    if not record.exists() or any(not p.is_file() for p in images):
        blender('alar-'+kind,'probe_region',folder,file=parent/'portrait.blend',log=folder/'exposure.log')
    proof=read(record)
    if not proof['restored'] or proof['header']!=digest(plan) or proof['images']!=[digest(p) for p in images]:
        raise ValueError('Local motion exposures no longer match this surface')
    return images


def measure(parent,view,opt=OPT):
    names,modes,v,base,q=geometry(parent,opt)
    coeff=design(len(names),opt)
    if not (SOURCE/'motion.json').exists():
        amounts=[safety(base,v,q,modes,a,opt)[1] for a in coeff]
        write(SOURCE/'motion.json',dict(names=names,amplitudes=amounts,settings=opt))
    details=read(SOURCE/'motion.json')
    if details['settings']!=opt or details['names']!=names:
        raise ValueError('Local shape registration changed')
    coefficients=coeff*np.array(details['amplitudes'])[:,None]
    frames=render(parent,SOURCE,view,modes,coefficients,'calibration',opt)
    return frames,modes,coefficients


class WeakResponse(ValueError):
    pass


def mask(view,opt):
    from .regions import masks,inflate
    a,b,c,d=site(view,opt)
    px=view['row']['face_width_px']/710.
    points=np.vstack(view['ann']['nostrils'])
    center=points.mean(0)
    y,x=np.ogrid[b:d,a:c]
    X=(x-center[0])/px
    Y=(y-center[1])/px
    regions=masks(view)
    blocked=inflate(regions['frame'],3.66*px)[b:d,a:c]
    nostrils=blur(regions['nostrils'][b:d,a:c],4.25*px)
    arch=np.exp(-((np.abs(X)-106.)/23.)**2-((Y+20.)/42.)**2)
    focus=.62+1.51*arch+1.35*nostrils
    weights=smooth((Y+106.)/20.)*smooth((38.-Y)/13.)*smooth((141.-abs(X))/14.)*focus*(1.-blocked)
    slots=(x//opt['block']+3*(y//opt['block']))%6==2
    return weights.astype('f'),slots,np.s_[b:d,a:c],px


def contrast(image,weights,px,opt):
    """Luminance and difference-of-Gaussian responses with support-normalized filtering."""
    y=(image@LUMA).astype('f')
    f=np.log(.131+np.maximum(0.,y))
    lum=[]
    for scale in opt['scales']:
        k=scale*px
        gate=blur(weights,k)
        lum.append(blur(f*weights,k)/np.maximum(.00017,gate))
    return np.stack([lum[0]-lum[1],lum[1]-lum[2],lum[2]-lum[3],lum[3]],axis=2)


def basis(measurements,coefficients):
    n=coefficients.shape[1]
    m=measurements
    a=m[1:1+2*n:2]
    b=m[2:1+2*n:2]
    scales=coefficients[1:1+2*n:2].diagonal()-coefficients[2:1+2*n:2].diagonal()
    return (a-b)/scales.astype('f')[:,None,None,None]


def compare_control(basis,samples,coefficients,train):
    """Evaluate combined deformations excluded from the central differences."""
    start=2*len(basis)+1
    diff=samples[start:]-samples[:1]
    linear=np.tensordot(coefficients[start:].astype('f'),basis,axes=(1,0))
    check=[strength(linear[:,:,:,j],diff[:,:,:,j],np.broadcast_to(train,diff[:,:,:,j].shape)) for j in range(4)]
    # Reduce leverage of a local derivative if direct measurements don't
    # support it on independent combined perturbations of this same person.
    var=(diff**2).mean(0)
    err=((linear-diff)**2).mean(0)
    floor=np.array([.000017,.000024,.000016,.000011],'f')
    certainty=(blur(var,4.336)+floor)/(blur(var+err,4.336)+1.71*floor)
    return np.clip(certainty,0.,1.),check


def inspect(view,opt):
    from .nasal import survey,nasal_measure
    w,held,box,px=mask(view,opt)
    gray=lambda img:cv.cvtColor(img,cv.COLOR_RGB2GRAY)*255.
    src=view['rgb'].astype('f')/255.
    goal=contrast(src[box],w,px,opt)
    reference=nasal_measure(gray(src),view)
    def scores(image):
        diff=contrast(image[box],w,px,opt)-goal
        loss=np.abs(diff)@np.array([.433,.537,.613,.342])
        folds=survey(view,gray(image))
        estimate=nasal_measure(gray(image),view)
        pos=np.mean([np.linalg.norm(a[0]-b[0]) for a,b in zip(estimate,reference)])
        spread=np.mean([abs(a[1]-b[1]) for a,b in zip(estimate,reference)])
        return dict(loss=np.average(loss,weights=w),held=np.average(loss,weights=w*held),
               train=np.average(loss,weights=w*(~held)),
               edge=np.mean([m['mae'] for m in folds]),shape=pos+.917*spread,position=pos,aperture=spread)
    return scores


def solve(parent,folder,view,opt):
    from .generate_textures import png
    prior=WORK/read(WORK/'microsurface.json')['best']
    if digest(prior/'delta.npy')!=digest(parent/'delta.npy'):
        raise WeakResponse('Geometry changed after measuring alar responses')
    files,modes,series=measure(prior,view,opt)
    weight,held,box,px=mask(view,opt)
    target=view['rgb'].astype('f')/255.
    same=lambda path:load_rgb(path,target.shape[1::-1])
    current=same(parent/'matched.png')
    train=weight*(~held)
    src=contrast(target[box],train,px,opt)
    samples=np.stack([contrast(same(f)[box],train,px,opt) for f in files])
    J=basis(samples,series)
    certainty,check=compare_control(J,samples,series,train)
    write(folder/'basis_check.json',check)
    if np.mean([x['correlation'] for x in check])<.46:
        raise WeakResponse('Unstable response under held oblique deformations')
    diff=src-contrast(current[box],train,px,opt)
    support=(train>.011)
    signal=J[:,support].reshape(len(J),-1).T
    names,_,v,base,q=geometry(parent,opt)
    coeffs=[np.zeros(len(names),'f')]
    diagnostics=[]
    for options in opt['objectives']:
        weights=train[:,:,None]*certainty*np.asarray(options['frequencies'])
        params,quality=infer(signal,diff[support].ravel(),weights[support].ravel(),options)
        diagnostics.append(dict(parameters=params,options=options,**quality))
        for factor in opt['factors']:
            trial=params*factor*opt['end_scale']
            _,amount=safety(base,v,q,modes,trial,opt)
            coeffs.append(amount*trial)
    coeffs=np.array(coeffs)
    images=render(parent,folder/'candidates',view,modes,coeffs,'validation',opt)
    observe=inspect(view,opt)
    rows=[observe(same(file)) for file in images]
    # Site selection never uses withheld residuals. Registration guards additionally
    # depend on the manually digitized arcs just as for the initial reconstruction.
    selection=[dict(row,loss=row['train']) for row in rows]
    i=rank(selection,opt)
    if not i:
        raise WeakResponse('Changes in contour would exceed the registered nose bounds')
    change=np.tensordot(coeffs[i].astype('f'),modes,axes=(0,0))
    png(folder/'registration.png',np.hstack([target[box],same(images[0])[box],same(images[i])[box]]))
    png(folder/'slope_trust.png',certainty[:,:,:3])
    written=folder/'profile.npy'
    np.save(written,(v+change).astype('f'))
    proposal=dict(parameters=dict(zip(names,coeffs[i])),selected=i,baseline=prior.name,candidates=rows,
          all_coefficients=coeffs,sha=digest(written),parent=digest(parent/'portrait.blend'),
          controls=check,surfaces=diagnostics,peak_mm=np.linalg.norm(change,axis=1).max(),test_sites=support.sum())
    write(folder/'profile.json',proposal)
    return proposal


def proposal(parent,folder,cfg,view):
    """Measure 23 individual cartilage and tip perturbations in both directions. Check combined shape predictions on six additional exposures, then bracket full nonlinear Cycles solutions with the current groom and lamps. Rebuild and audit both surfaces."""
    from .registered_variant import apply as register_surface
    from .generate_textures import load_level
    from .anchor import proposal as seat
    cv.setNumThreads(5)
    report=folder/'profile.json'
    if not report.exists():
        solve(parent,folder,view,OPT)
    value=read(report)
    path=folder/'profile.npy'
    if value['sha']!=digest(path) or value['parent']!=digest(parent/'portrait.blend'):
        raise ValueError('Stale nose proposal')
    final=np.load(path)
    base=load_level(0,1)[0]
    check=register_surface(parent,folder,cfg,base,final)
    strands=seat(parent,folder,cfg,view)
    if any(x['after']['unattached'] or x['after']['submerged_tips'] for x in strands['diagnostics'].values()):
        raise ValueError('Nasal fit detached the groom')
    cfg['quality']=OPT['samples']
    return dict(options=OPT,chosen=value['parameters'],peak_mm=value['peak_mm'],
              geometric_check=check,contact=strands['diagnostics'])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    view=selected()[0]
    data=read(folder/'profile.json')
    scores=data['candidates']
    observed=inspect(view,OPT)
    a,b=[observed(load_rgb(k/'matched.png',view['rgb'].shape[1::-1])) for k in [parent,folder]]
    i=data['selected']
    local=(rank([a,b],OPT)==1 and b['loss']<a['loss'] and b['held']<a['held'] and
           scores[i]['held']<scores[0]['held']*1.014)
    match=consistency(parent,folder,before,after,['nose','skin'])
    guard=OPT['guard']
    ok=(local and match['dino'][1]<match['dino'][0]*guard['patch'] and
        match['aligned'][1]>match['aligned'][0]-guard['aligned'] and
        (match['regional'][1,0]<match['regional'][0,0]*1.017 or match['color_improved']))
    return bool(ok),dict(prior=a,final=b,geometric_gain=local,screen=[scores[0],scores[i]],**match)


def main():
    from . import binocular
    binocular.main()
    import sys
    from .surface_pass import search
    from .analyze_photos import selected
    reason='' if 'alar' in selected()[0]['ann'] else 'No registered alar observations'
    write(SOURCE/'eligibility.json',dict(skip=reason))
    search(sys.modules[__name__],'binocular','alar','p95_ala','front left45 right45 face bare_face skin',
           reason,errors=(WeakResponse,))


if __name__=='__main__':
    main()
