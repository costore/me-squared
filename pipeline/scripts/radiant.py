"""Joint lamp, camera and spatial PBR inverse problem with measured Cycles transport."""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from .common import ROOT,read,write,CP,digest
from .irradiance import display,pseudo_huber,profiles,spectrum
from .transport import LUMA


def propose_directions(opt):
    from .shadow_rays import layout
    return [dict(**q,distance_m=d) for d in opt['distance_m']
            for q in layout(range(*opt['range_x']),range(*opt['range_y']),d)]


def choose_model(base,rows,opt):
    valid=[r for r in rows if r['broad']<=base['broad']*opt['max_broad_ratio']
           and r['glare']<=base['glare']+opt['max_new_glare']]
    def loss(row):
        return row['loss']+opt['contrast_priority']*row['signed_contrast_mae']
    return min(valid,key=loss) if valid else None


def rescale_derivative(image,base,reflected):
    """A Lambertian perturbation scales with incoming flux. Limit the ratio at grazing angles."""
    ratio=(image+.071)/(base+.071)
    active=(ratio>.55)&(ratio<1.46)
    return image+np.clip(ratio,.55,1.46)*reflected,1.+active*reflected/(base+.071)


def radiometric_objective(pack,prior,camera,pressure,opt):
    """Compute a differentiable S-curve response and the adjoint of the photometric residual."""
    w=pack['pixel_weight']
    n=len(w)
    m=len(prior)
    profile=pack['profile_weight']
    design=pack['matrix']
    A=np.ascontiguousarray(pack['response'],dtype='d')
    K=np.ascontiguousarray(pack['skin'],dtype='d')
    goal=pack['desired']
    def emit(gain):
        return pack['fixed']+np.einsum('nci,ic->nc',A,gain)
    ref=display(emit(prior),camera['gamma'],camera['exposure'])[0]
    h,l=pack['shape']
    size=h*l
    p=opt['calibration']
    power=.5*(prior.max(1)+prior.min(1))
    color=(prior-power[:,None])/(opt['range']*np.maximum(.000001,power[:,None]))
    scale=np.r_[np.tile([p['power']]+[p['chroma']]*3,m),p['tone'],np.full(8*size,p['local'])]
    bounds=([(0.,opt['max_input'])]+[(-1.,1.)]*3)*m+[tuple(opt['gamma_bounds'])]
    bounds.extend(list(zip(-np.array(opt['limit']),opt['limit']))*size)
    bounds=np.array(bounds)/scale[:,None]
    start=np.r_[np.column_stack((power,color)).ravel(),camera['gamma'],np.zeros(8*size)]
    start=np.clip(start/scale,bounds[:,0],bounds[:,1])
    graph=sparse.vstack([sparse.kron(sparse.eye(h),sparse.diags([-1,1],[0,1],shape=(l-1,l))),
                         sparse.kron(sparse.diags([-1,1],[0,1],shape=(h-1,h)),sparse.eye(l))])
    support=max(1,np.count_nonzero(design.T@np.max(abs(K),axis=(1,2))))
    regular=((opt['skin_ridge']*sparse.eye(size)+opt['skin_slope']*(graph.T@graph))/support).tocsr()

    def decode(x):
        v=x*scale
        return (spectrum(v[:4*m].reshape(m,4),opt['range'])[0],v[4*m],
                v[4*m+1:].reshape(-1,8))

    def objective(x):
        v=x*scale
        lamp=v[:4*m].reshape(m,4)
        gamma=v[4*m]
        field=v[4*m+1:].reshape(-1,8)
        gain,backwards=spectrum(lamp,opt['range'])
        image,deriv=display(emit(gain),gamma,camera['exposure'])
        material=np.einsum('nci,ni->nc',K,design@field)
        predicted,adjusted=rescale_derivative(image,ref,material)
        error=predicted-goal
        color,g=pseudo_huber(error[:n],w[:,None]/3.,.052)
        lines,dl=profiles((error[n:]@LUMA).reshape(profile.shape),profile,pack['u'])
        gradient=np.concatenate([g,pressure*dl.reshape(-1,1)*LUMA])
        mul=np.clip((image+.071)/(ref+.071),.55,1.46)
        curvature=regular@field
        g_skin=design.T@np.einsum('nci,nc->ni',K,gradient*mul)+curvature
        gradient*=adjusted
        curve=gamma-camera['gamma']
        g_gamma=2.*opt['gamma_penalty']*curve-np.sum(gradient*image*np.log(np.maximum(image,1.e-8)))/gamma
        flux=gain-prior
        g_light=backwards(np.einsum('nci,nc->ic',A,gradient*deriv)+2.*opt['ridge']*flux)
        g_light[:,1:]+=2.*opt['chroma']*lamp[:,1:]
        cost=(color+pressure*lines+.5*np.sum(curvature*field)+opt['gamma_penalty']*curve**2
              +opt['chroma']*np.sum(lamp[:,1:]**2)+opt['ridge']*np.sum(flux**2))
        return cost*1.e5,scale*1.e5*np.r_[g_light.ravel(),g_gamma,g_skin.ravel()]
    return objective,start,bounds,decode


def pick(bank,score,strength,count,minimum):
    """First cover the independently visible arcs. Resolve the residual with diverse positions."""
    a,b=np.deg2rad(np.array([[row['azimuth'],row['elevation']] for row in bank])).T
    axis=np.c_[np.sin(a)*np.cos(b),np.cos(a)*np.cos(b),np.sin(b)]
    radius=np.log(np.array([l['distance_m'] for l in bank]))
    use=[]
    ok=np.ones(len(bank),bool)
    def take(data):
        if not ok.any() or len(use)==count:
            return
        i=int(np.argmax(np.where(ok,data,-np.inf)))
        if data[i]<.025:
            return
        use.append(i)
        d=np.rad2deg(np.arccos(np.clip(axis@axis[i],-1.,1.)))
        ok[np.hypot(d,8.43*(radius-radius[i]))<minimum]=False
    average=np.average(score,0,weights=strength)
    for row in score:
        if row.max()>.136:
            take(.843*row+.157*average)
    for j in range(count):
        take(average if j%3 else .66*average+.34*score[j//3%len(score)])
    return use


def add_skin(pack,data,jac,spacing):
    from .raster import sample
    from .spatial_pbr import lattice
    h,w=jac.shape[:2]
    ids=data['ids']
    vertices=np.concatenate([np.c_[ids%w,ids//w],data['xx'].reshape(-1,2)])
    pack['matrix'],pack['shape']=lattice(vertices,(w,h),spacing)
    pack['skin']=sample(np.ascontiguousarray(jac,'f').reshape(h,w,24),vertices).reshape(-1,3,8)
    pack['spacing']=spacing


def simulate(data,pack,item,exposure,base,coefficients,J,trust):
    from .spatial_pbr import dense
    from .irradiance import predict
    x=predict(data,item['gains'],item['gamma'],exposure)
    field=dense(coefficients,pack['shape'],base.shape[1::-1],pack['spacing'])*trust
    material=np.einsum('hwci,hwi->hwc',J,field)
    y,unused=rescale_derivative(x,base,material)
    return np.clip(y,0.,1.),field


def survey(parent,folder,view,opt):
    """Trace the source position at three distances, preserving cross-section holdouts."""
    from .practicals import scan
    from .regions import blur
    from .shadow_rays import traces,line_quality
    from .runtime import blender
    stem=folder/'beam_angles'
    stem.mkdir(exist_ok=True,parents=True)
    cache=stem/'choices.json'
    parts=traces(view)
    source=digest(parent/'portrait.blend')
    bank=propose_directions(opt)
    header=dict(file=source,layout=bank,paths=view['ann']['cast_shadow_bands'])
    record=stem/'spec.json'
    if record.exists() and read(record)!=header:
        raise ValueError('Angle survey requires a new working directory')
    write(record,header)
    if cache.exists():
        return read(cache)
    xy=np.vstack([a['coords'] for a in parts])
    np.save(stem/'receiver.npy',xy)
    proof=stem/'trace.json'
    transport=stem/'angular.npz'
    if not (proof.exists() and transport.exists()):
        blender('indoor-rays','probe_shadow',stem,file=parent/'portrait.blend',log=stem/'sweep.log')
    if read(proof)['layout']!=digest(record) or read(proof)['checksum']!=digest(transport):
        raise ValueError('Illumination transport probe does not match the angles')
    y=blur((view['rgb'].astype('f')/255.)@LUMA,1.75)
    from .feedback import load_rgb
    guide=blur(load_rgb(parent/'matched.png',view['rgb'].shape[1::-1])@LUMA,1.75)
    with np.load(transport) as a:
        vis=a['visible'].reshape(xy.shape[:2])
        occ=a['occlusion'].reshape(-1,*vis.shape)
        irr=a['irradiance'].reshape(occ.shape)
    training=[];control=[]
    start=0
    for k,part in enumerate(parts):
        end=start+len(part['coords'])
        active=np.s_[start:end]
        pts=part['coords']
        src=scan(y,pts)
        observed=scan(guide,pts)
        target=np.maximum(.013,src+.39*(src-observed))
        mask=part['weight']*vis[active]
        held=(np.arange(start,end)//3)%5==1
        for use,store in [(~held,training),(held,control)]:
            direct=irr[:,active][:,use].astype('f')
            direct*=np.array([e['distance_m']**2 for e in bank],'f')[:,None,None]
            store.append(line_quality(target[use],occ[:,active][:,use],direct,mask[use],part['u']))
        start=end
    train,test=np.stack(training),np.stack(control)
    ids=pick(bank,train,opt['channel_weight'][:len(parts)],opt['emitter_count'],opt['separation'])
    result=[dict(**bank[i],train=train[:,i],test=test[:,i],index=i) for i in ids]
    write(cache,result)
    return result


def laminate(original,choices,opt):
    """Use constant angular diameter and normalize total power by baseline distance squared."""
    from .penumbra import sample_layout
    lamps,prior=sample_layout(original,opt)
    for r in choices:
        d=r['distance_m']
        lamps.append(dict(position=r['position'],target=r['target'],diameter=opt['diameter_at_m']*d,
                     energy=opt['energy']*(d/opt['radius'])**2,path='%02d.exr'%len(lamps)))
    return lamps,np.pad(prior,[(0,len(choices)),(0,0)])


def sweep(parent,folder,cfg,opt,choices):
    from .runtime import blender
    lamps,prior=laminate(cfg['light']['calibrated'],choices,opt)
    table=folder/'lights/layout.json'
    header=dict(parent=parent.name,parent_sha=digest(parent/'portrait.blend'),
                cfg=opt,prior=prior.tolist(),lights=lamps)
    if table.exists() and read(table)!=header:
        raise ValueError('Partial light study belongs to a different surface')
    write(table,header)
    check=table.parent/'complete.json'
    if not check.is_file() or any(not (table.parent/key).exists() for key in
                    ['fixed.exr']+[k['path'] for k in lamps]):
        blender('indoor-sweep','probe_penumbra',table.parent,file=parent/'portrait.blend',log=folder/'lights.log')
    if read(check)['layout_sha']!=digest(table) or read(check)['count']!=len(lamps)+1:
        raise ValueError('Invalid indoor measurement')
    return lamps,prior


def dermal_model(opt):
    spatial=read(ROOT/'configs/spatial-pbr.json')
    spatial.update(probe_samples=opt['material_probes'],percent=opt['resolution_pct'],
                   samples=opt['samples'],seed=opt['probe_seed'],spacing_px=opt['spacing_px'])
    return spatial


def characterize(view,parent,folder,camera,opt):
    from . import spatial_pbr as m
    from .regions import blur,smooth
    settings=dermal_model(opt)
    path=m.capture(parent,folder,settings)
    base,J,check=m.measure(path,camera,settings)
    h,w=base.shape[:2]
    px=view['row']['face_width_px']/710.*w/view['rgb'].shape[1]
    pred=np.einsum('hwci,i->hwc',J,np.array(settings['test'],'f'))
    area,cast,components=m.resized_mask(view,(w,h))
    pair=[blur(x,2.38*px) for x in (pred,check)]
    tests={k:m.check_differential(*pair,r*area) for k,r in components.items() if (r*area).sum()>174.}
    write(folder/'derivatives.json',tests)
    reliability=m.trust_map(tests,components)
    blend=blur(np.clip(area*blur(reliability,px*2.21),0.,1.),px*4.64)
    # The strongest of the labelled frame-shadow profiles are explicitly
    # excluded from pigment fitting. Corrections apply only on observed tissue.
    trust=np.ones_like(J[:,:,0,:])
    trust=m.suppress(trust,cast.astype('f'))*smooth((blend-.019)/.52)[:,:,None]
    return J,trust,px


def solve_transport(parent,folder,cfg,view,opt,lamps,prior):
    import cv2 as cv
    from .regions import blur
    from .practicals import gather_data
    from .irradiance import pack_data,predict,measure
    from .journal import signature
    from .generate_textures import png
    cv.setNumThreads(4)
    cam=cfg['camera']
    raw,trust,px=characterize(view,parent,folder,cam,opt)
    data=gather_data(folder/'lights',lamps,view,opt)
    pack=pack_data(data,view,opt,prior,cam,parent/'matched.png')
    h,w=data['weight'].shape
    kernel=raw*trust[:,:,None,:]
    filt=blur(kernel.reshape(h,w,24),opt['scales'][0]).reshape(kernel.shape)
    add_skin(pack,data,filt,opt['spacing_px']*px)
    baseline=predict(data,prior,cam['gamma'],cam['exposure'])
    def score(image):
        sat=np.maximum(0.,image.max(-1)-.965)
        glare=np.sum((sat/.035)**2*data['weight'])/max(.1,data['weight'].sum())
        return dict(**measure(data,image,opt),glare=glare)
    initial=score(baseline)
    stamp=signature(digest(parent/'matched.png'),[opt,cam],[ROOT/'scripts/radiant.py',
              folder/'lights/layout.json',folder/'sensitivity/schedule.json'])
    out=folder/'fits'
    out.mkdir(exist_ok=True)
    items=[]
    for i,pressure in enumerate(opt['profiles']):
        file=out/('%02d.json'%i)
        item=read(file) if file.exists() else {}
        if item.get('stamp')!=stamp or not file.with_suffix('.npy').exists():
            func,x,bounds,decode=radiometric_objective(pack,prior,cam,pressure,opt)
            result=minimize(func,x,method='L-BFGS-B',bounds=bounds,jac=True,
                options=dict(maxiter=opt['iterations'],ftol=1.e-11,gtol=1.e-7,maxcor=14))
            if not np.all(np.isfinite(result.x)):
                raise ValueError('Non-finite joint inverse solution')
            gains,gamma,field=decode(result.x)
            item=dict(index=i,stamp=stamp,gamma=gamma,gains=gains,pressure=pressure,
                 initial=func(x)[0],final=result.fun,iterations=result.nit,termination=str(result.message),
                 converged=bool(result.success))
            image,grid=simulate(data,pack,item,cam['exposure'],baseline,field,raw,trust)
            item.update(score(image))
            png(file.with_suffix('.png'),image)
            np.save(file.with_suffix('.npy'),field)
            write(file,item)
        print('Joint',pressure,'broad',item['broad'],'shadow',item['signed_contrast_mae'],
               'glare',item['glare'],'loss',item['loss'],flush=True)
        items.append(item)
    best=choose_model(initial,items,opt)
    selected=best if best is not None else min(items,key=lambda a:a['loss'])
    field=np.load(out/('%02d.npy'%selected['index']))
    image,grid=simulate(data,pack,selected,cam['exposure'],baseline,field,raw,trust)
    np.savez(folder/'fields.npz',grid=grid,hold=data['held'],weight=trust[:,:,0])
    png(folder/'gain.png',np.clip(.5+.55*grid[:,:,:3],0.,1.))
    return dict(before=initial,fit=selected,alternatives=items,approved=best is not None,options=opt,
                valid=read(folder/'derivatives.json'),fit_pixels=len(data['ids']),lattice=pack['shape'],
                held_bands=data['hold_profile'].sum(),parent=digest(parent/'portrait.blend'))


def proposal(parent,folder,cfg,view):
    """Jointly solve bounded area source spectra and calibrated two-dimensional skin response on a common camera. Use a multi-distance geometric occlusion test before measuring irradiance and material derivatives. Validate withheld bands against an actual Cycles rendering."""
    from .practicals import active_lamps
    from .spatial_pbr import apply
    opt=read(ROOT/'configs/joint-transport.json')
    target=folder/'solution.json'
    if not target.is_file():
        choices=survey(parent,folder,view,opt)
        lamps,prior=sweep(parent,folder,cfg,opt,choices)
        result=solve_transport(parent,folder,cfg,view,opt,lamps,prior)
        write(target,result)
    result=read(target)
    if result['parent']!=digest(parent/'portrait.blend') or result['options']!=opt:
        raise ValueError('Optical study inputs have changed')
    layout=read(folder/'lights/layout.json')['lights']
    best=result['fit']
    cfg['camera']['gamma']=best['gamma']
    cfg['light']['calibrated']=active_lamps(np.array(best['gains']),layout)
    maps=apply(parent,folder,cfg,dermal_model(opt),view)
    return dict(maps=maps,energy=cfg['light']['calibrated'],accepted_by_surrogate=result['approved'],
                probe_count=len(layout)+19,prediction=[result['before'],best],options=opt)


def criterion(parent,folder,before,after):
    from .irradiance import criterion as compare
    ok,record=compare(parent,folder,before,after)
    accepted=read(folder/'solution.json')['approved']
    old=record['baseline']
    new=record['rendered']
    d=record['patches']['dino']
    record.update(approved=accepted)
    return bool(accepted and d[1]<=d[0]*1.034 and (ok or (new['loss']<old['loss']*.972 and
          new['signed_contrast_mae']<old['signed_contrast_mae']))),record


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .spatial_pbr import DifferentialFailure
    from .analyze_photos import selected
    reason='' if 'cast_shadow_bands' in selected()[0]['ann'] else 'No registered frame-shadow arcs'
    search(sys.modules[__name__],'wire_depth','joint','p85_transport','bare_face front face eye left45 right45',
           reason,errors=(DifferentialFailure,))
