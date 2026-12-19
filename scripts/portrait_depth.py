"""Response-calibrated shape evidence from the registered photo and measured Cycles probes."""
import numpy as np
import cv2 as cv
from scipy.linalg import hadamard
from .regions import smooth
from .common import read,write,CP,ROOT,digest

OPT=read(ROOT/'configs/portrait-depth.json')
BASE=CP/'33_portrait_depth'


def field(v,opt=OPT):
    """Compact shape displacements in the ICT head axes, with fixed soft contacts."""
    x,y,z=v.T
    a=np.abs(x)
    external=smooth((z-52.)/22.)*smooth((y+84.)/14.)*smooth((72.-a)/14.)
    # Leave the fitted eyelids, rim rests, oral contact and internal features fixed.
    lids=1.-smooth((25.-abs(a-32.))/7.)*smooth((17.-abs(y-34.))/8.)
    pads=1.-smooth((11.-abs(a-12.))/6.)*smooth((13.-abs(y-23.))/5.)
    mouth=1.-smooth((39.-a)/12.)*smooth((24.-abs(y+26.))/10.)
    bridge=1.-smooth((21.-a)/4.)*smooth((102.-z)/17.)
    safe=external*lids*pads*mouth*bridge
    columns=[]
    for cx,cy,rx,ry in opt['modes'].values():
        r2=((x-cx)/rx)**2+((y-cy)/ry)**2
        columns.append(smooth(1.-r2)*safe)
    b=np.stack(columns,axis=1)
    # Smoothly limit the sum for overlaps of adjacent modes.
    limit=opt['safety_mm']/opt['amplitude_mm']
    return b/(1.+(b.sum(axis=1,keepdims=True)/limit)**8)**.125


def controls(n,opt=OPT):
    # Reserve the constant column for the baseline, another for response noise.
    size=2**int(np.ceil(np.log2(n+2)))
    return hadamard(size)[:,1:n+1].astype(float)*opt['amplitude_mm']


def probes(v,cam,b,design,opt=OPT):
    axis=(v-cam.origin)/cam.depth(v)[:,None]
    variations=((design@b.T)[:,:,None]*axis[None]).astype('f')
    if not np.isfinite(variations).all() or np.max(abs(variations))>opt['safety_mm']+1.e-4:
        raise ValueError('Unsafe displacement envelope')
    return variations


def align(raw,depth,weight,scale_range=(15.,4000.)):
    """Robust affine conversion from relative DAViD depth to the rendered camera gauge."""
    x=np.asarray(raw,float)
    y=np.asarray(depth,float)
    w=np.asarray(weight,float)
    idx=(w>0.)&np.isfinite(x+y+w)
    x,y,w=x[idx],y[idx],w[idx]
    if len(x)<25 or np.ptp(x)<1.e-6:
        raise ValueError('Insufficient variation for relative depth calibration')
    base=w.copy()
    for j in range(7):
        mx,my=np.average(x,weights=w),np.average(y,weights=w)
        slope=np.sum(w*(x-mx)*(y-my))/np.maximum(np.sum(w*(x-mx)**2),1.e-10)
        intercept=my-slope*mx
        err=y-(slope*x+intercept)
        scale=max(.044,1.4826*np.median(abs(err)))
        w=base/(1.+(err/(2.44*scale))**2)
    if not scale_range[0]<slope<scale_range[1]:
        raise ValueError('Incompatible relative depth orientation or scale')
    corr=np.sum(w*(x-mx)*(y-my))/np.sqrt(np.sum(w*(x-mx)**2)*np.sum(w*(y-my)**2))
    return dict(slope=float(slope),offset=float(intercept),trimmed_mae=float(np.average(abs(err),weights=w)),
                correlation=float(corr),support=len(x))


def response(values,code,geometric,weight,opt=OPT):
    """Decode a measured response, then test direction against the known 3D displacement."""
    if np.linalg.matrix_rank(np.c_[np.ones(len(code)),code])<code.shape[1]+1:
        raise ValueError('Underdetermined shape perturbations')
    measured=np.linalg.lstsq(np.c_[np.ones(len(code)),code],values,rcond=1.e-8)[0][1:].T
    w=weight[:,None]
    # Restrict the angle check to each mode's support. Distant network changes
    # from the same crop or color normalization cannot validate displacement.
    w=w*(np.abs(geometric)>.025*np.maximum(np.max(abs(geometric),axis=0),1.e-8))
    true=np.sum(w*geometric**2,axis=0)
    dot=np.sum(w*measured*geometric,axis=0)
    strength=np.sum(w*measured**2,axis=0)
    gain=dot/np.maximum(true,1.e-10)
    corr=dot/np.sqrt(np.maximum(1.e-16,strength*true))
    valid=(gain>=opt['response_min'])&(gain<2.65)&(corr>opt['agreement_min'])
    return dict(measured=measured,gain=gain,agreement=corr,usable=valid,signal=true)


def calibration(v,cam,b,opt=OPT):
    code=controls(b.shape[1],opt)
    coef=np.cos(np.arange(b.shape[1])*2.3451+.26)*.94
    plan=np.vstack([code,np.zeros_like(coef),coef,-coef])
    schedule=dict(training=list(range(len(code))),neutral=len(code),test=[len(code)+1,len(code)+2],
                  coefficients=plan.tolist(),modes=list(opt['modes']))
    return probes(v,cam,b,plan,opt),schedule


def complete(folder,n):
    log=folder/'verification.json'
    if not log.is_file():
        return False
    result=read(log)
    return bool(result['restored'] and result['plan']==digest(folder/'plan.json') and
                len(result['images'])==n and all(
                  (folder/('%02d.png'%i)).is_file() and digest(folder/('%02d.png'%i))==key
                  for i,key in enumerate(result['images'])))


def geometry(parent):
    from .generate_textures import load_level
    from .reconstruct_face import restore
    v,_,q,_=load_level(0,1)
    v=v.astype(float)+np.load(parent/'delta.npy')
    cam=restore(CP/'03_relief')[0].cameras[0]
    return v,q,cam


def roots(parent,v,cam,opt):
    groom=CP/read(parent/'params.json').get('hair_variant','07_groom')
    result={}
    with np.load(parent/'bindings.npz') as bindings:
        for name in read(groom/'groom.json'):
            with np.load(groom/(name+'.npz')) as hair:
                x=hair['positions'][:,0]+bindings[name]
            result[name+'_basis']=field(x,opt).astype('f')
            result[name+'_rays']=((x-cam.origin)/cam.depth(x)[:,None]).astype('f')
    return result


def capture(parent,folder,opt=OPT):
    from .runtime import blender
    from .bake import check_normals
    v,q,cam=geometry(parent)
    moves,study=calibration(v,cam,field(v,opt),opt)
    if any(check_normals(v,v+move,q) for move in moves):
        raise ValueError('Reversed triangle in calibration')
    folder.mkdir(exist_ok=True,parents=True)
    scene=parent/'portrait.blend'
    path=folder/'probes.npz'
    if not path.is_file():
        tmp=folder/'writing.npz'
        np.savez_compressed(tmp,moves=moves,**roots(parent,v,cam,opt))
        tmp.replace(path)
    with np.load(path) as geo:
        if not np.array_equal(geo['moves'],moves):
            raise ValueError('Depth calibration geometry changed')
    spec=dict(scene=digest(scene),study=study,variants=digest(path),resolution=opt['resolution'],
              safety_mm=opt['safety_mm'],samples=opt['probe_spp'],code=digest(ROOT/'scripts/probe_head.py'))
    manifest=folder/'plan.json'
    if manifest.exists() and read(manifest)!=spec:
        raise ValueError('Head or calibration settings changed')
    write(manifest,spec)
    if not complete(folder,len(moves)):
        blender('Head calibration','probe_head',folder,file=scene,log=folder/'study.log')
    if not complete(folder,len(moves)):
        raise ValueError('Incomplete head calibration')
    return study


def depths(fields,depth,weight,reference):
    fixed=weight*reference
    # ViT-L depth-only and multi-task exports have opposite numeric orientations.
    # Determine the convention exclusively on the render with known 3D data.
    ok=fixed>.0
    matched=np.asarray(fields['matched'],float)[ok]
    rho=np.corrcoef(matched,depth[ok])[0,1] if np.ptp(matched)>1.e-7 else 0.
    if not np.isfinite(rho) or abs(rho)<.73:
        raise ValueError('Relative depth does not follow the registered surface')
    low,high=np.percentile(matched,[10,90])
    factor=np.sign(rho)*.1/max(high-low,1.e-7)
    gauges={}
    values={}
    for k,raw in fields.items():
        data=(np.asarray(raw,float)-low)*factor
        gauge=align(data,depth,fixed)
        if gauge['correlation']<.73:
            raise ValueError('Depth prediction disagrees with the registered camera')
        gauge.update(native_slope=gauge['slope']*factor,orientation=int(np.sign(rho)),
                     native_offset=gauge['offset']-gauge['slope']*factor*low)
        gauges[k]=gauge
        values[k]=data*gauge['slope']+gauge['offset']
    return gauges,values


def consensus(values,valid,max_step):
    """Robust shrinkage over model, crop and reflection replicates."""
    values=np.asarray(values)
    valid=valid&np.isfinite(values)
    result=[]
    for x,w in zip(values.T,valid.T,strict=True):
        y=x[w]
        if not len(y):
            result.append((0.,0.,0.,0.))
            continue
        center=np.median(y)
        spread=1.4826*np.median(abs(y-center))
        consistency=np.mean(np.sign(y)==np.sign(center))/(1.+(spread/(.15+abs(center)))**2)
        limited=max_step*np.tanh(center/max_step)
        change=limited*consistency if w.mean()>=.51 and consistency>.64 else 0.
        result.append((change,center,spread,consistency))
    a,b,c,d=np.asarray(result).T
    return dict(change=a,median=b,mad=c,consistency=d,count=np.sum(valid,axis=0))


def predictive_error(truth,prediction,weight):
    signal=np.sum(weight*truth**2)
    if signal<1.e-9:
        raise ValueError('No withheld response signal')
    return float(np.sqrt(np.sum(weight*(truth-prediction)**2)/signal))


def domain(view,parent,opt=OPT):
    """Area weights per visible vertex. One set of head axes for every prediction."""
    from .bake import recompute
    from .raster import rasterize,sample
    from .regions import masks,safe_skin,inflate,blur
    from .face_model import triangulate
    from .groom import unit
    v,q,cam=geometry(parent)
    xy=cam.project(v)
    z=cam.depth(v)
    n=recompute(v,q)
    b=field(v,opt)
    ext=q[:11144*4]
    screen=rasterize(xy,triangulate(ext),z,cam.w,cam.h,True)[0]
    scale=view['row']['face_width_px']/710.
    m=masks(view)
    mask=safe_skin(m,scale)
    masked=np.maximum.reduce([m[k] for k in ('frame','eyes','nostrils','lip')])
    mask*=1.-blur(inflate(masked,8.*scale),5.22*scale)
    confidence=np.clip(sample(mask,xy),0.,1.)
    confidence*=smooth((1.23-abs(sample(screen,xy)-z))/1.1)
    confidence*=smooth((np.sum(n*unit(cam.origin-v),axis=1)-.185)/.413)
    x,y,a=v.T
    confidence*=smooth((72.-abs(x))/15.)*smooth((a-53.)/25.)
    confidence*=smooth((y+78.)/11.)*smooth((105.-y)/16.)
    # Nonuniform quad density near the mouth and nose cannot define the gauge.
    qa,qb,qc,qd=ext.T
    area=.5*np.linalg.norm(np.cross(v[qa]-v[qc],v[qb]-v[qd]),axis=1)
    mass=np.bincount(ext.ravel(),np.repeat(area/4.,4),minlength=len(v))
    weight=confidence*np.clip(mass,.12,2.05)
    ids=np.flatnonzero(weight>.008)
    if len(ids)<opt['minimum_support']:
        raise ValueError('No registered unobstructed skin for shape evidence')
    size=18.315*scale
    tiles=np.floor(xy[ids]/size).astype('i')
    held=(tiles[:,0]+3*tiles[:,1])%5==1
    reference=.026+.974*(1.-smooth((b[ids].max(1)-.013)/.185))
    return dict(v=v,q=q,cam=cam,ids=ids,xy=xy[ids],normal=n[ids]@cam.r.T,z=z[ids],weight=weight[ids],
                confidence=confidence[ids],basis=b,reference=reference,held=held,scale=scale)


def norm_response(geo,settings=OPT):
    from .bake import recompute
    v,cam,q,b,ids=(geo[k] for k in ('v','cam','q','basis','ids'))
    limit=.335
    signs=np.vstack([np.eye(b.shape[1]),-np.eye(b.shape[1])])*limit
    offsets=probes(v,cam,b,signs,settings)
    n=np.stack([recompute(v+move,q)[ids]@cam.r.T for move in offsets],axis=2)
    a,c=np.split(n,2,axis=2)
    return (a-c)/(2*limit)


def solve(J,target,weight,usable,ridge,cut):
    y=np.ravel(target)
    X=J.reshape(len(y),-1)
    support=weight.repeat(len(y)//len(weight))
    change=np.zeros(X.shape[1])
    if not np.any(usable):
        return change
    X=X[:,usable]
    mass=np.sum(support[:,None]*X*X,axis=0)
    penalty=np.diag(np.maximum(1.e-8,ridge*mass))
    w=support.copy()
    for _ in range(5):
        Xt=X.T*w
        delta=np.linalg.solve(Xt@X+penalty,Xt@y)
        residual=X@delta-y
        w=support/(1.+(residual/cut)**2)
    change[usable]=delta
    return change


def test_response(values,code,geometric,weight,check,validation,opt=OPT):
    a=response(values,code,geometric,weight,opt)
    expected=a['measured']@validation
    depends=np.abs(geometric)>.083*np.abs(geometric).max(axis=0)
    verify=weight*depends.any(1)
    if np.sum(check**2*verify)<1.e-9:
        a.update(independent_error=100.,local_error=[100.]*len(validation))
        a['usable'][:]=False
        return a
    a['independent_error']=predictive_error(check,expected,verify)
    local=np.sqrt(np.sum(((check-expected)**2*weight)[:,None]*depends,axis=0)/
                   np.maximum(np.sum((check**2*weight)[:,None]*depends,axis=0),1.e-8))
    a['local_error']=local
    a['usable']&=(local<opt.get('local_error',1.04))&(a['independent_error']<opt.get('global_error',.92))
    return a


def measure(original,proposed,weight,held,cut):
    """Paired, independent regional Huber RMSE on the same observable pixels."""
    def loss(e):
        a=np.abs(e)
        huber=np.where(a<cut,a*a,cut*(2.*a-cut))
        return float(np.sqrt(np.average(huber[held],weights=weight[held])))
    old=loss(original)
    new=loss(proposed)
    return dict(before=old,after=new,ratio=new/max(old,1.e-9))


def acquisition(view,parent,root,opt=OPT):
    from . import david
    from .feedback import load_rgb
    # Keep every exposure registered. This resampling standardizes coordinates,
    # it does not turn the low resolution measurement into high frequency evidence.
    source=view['rgb']
    size=source.shape[1::-1]
    paired=dict(photo=source,matched=load_rgb(parent/'matched.png',size))
    shots=root/'shots'
    series=capture(parent,shots,opt)
    ref=david.predict(view,paired,root/'training')
    controls={}
    for i in range(len(series['coefficients'])):
        key='matched' if i==series['neutral'] else ('d%02d'%i)
        controls[key]=load_rgb(shots/('%02d.png'%i),size)
    # Use only the central training crop for sensitivity. Reserve the tight
    # crop, the corresponding flip and spatial tiles for the final comparison.
    schedule=dict(david.OPT,scales=[david.OPT['scales'][1]],mirror=[False])
    responses=david.predict(view,controls,root/'controls',schedule)
    return ref,responses,series


def channel(kind,geo,fields):
    from .normal_prior import calibrate_axes
    active=np.logical_and.reduce([item['inside'] for item in fields.values()])
    keep=(~geo['held'])*active
    if kind=='depth':
        raw={k:item[kind] for k,item in fields.items()}
        calibration,aligned=depths(raw,geo['z'],geo['weight']*keep,geo['reference'])
    elif kind=='normal':
        _,calibration=calibrate_axes(geo['normal'],fields['matched']['normal'],geo['confidence']*keep)
        if min(calibration['correlations'][:2])<.58 or calibration['correlations'][2]<.28:
            raise ValueError('Unknown normal convention or occluded surface')
        aligned={tag:r['normal']*calibration['signs'] for tag,r in fields.items()}
    else:
        raise ValueError('Unsupported observable')
    values={k:data-aligned['matched'] for k,data in aligned.items()}
    return dict(values=values,alignment=calibration,inside=active,kind=kind)


def calibrate(observations,nominal,series,geo,opt):
    slots=series['training']
    code=np.asarray(series['coefficients'])
    a,b=series['test']
    def readout(i):
        return observations['values']['d%02d'%i].ravel()
    values=np.stack([readout(i) for i in slots])
    weight=geo['weight']*observations['inside']
    J=nominal.reshape(values.shape[1],-1)
    actual=(readout(a)-readout(b))*.5
    ctrl=(code[a]-code[b])*.5
    fit=test_response(values,code[slots],J,weight.repeat(len(actual)//len(weight)),actual,ctrl,opt)
    # Very low-frequency depth drift and contour hallucinations occur beyond
    # known perturbations. Restrict the measured correction to the moved area.
    strength=J/np.maximum(abs(J).max(0),1.e-8)
    blend=opt['observed_fraction']
    measured=fit['measured']
    local=smooth(abs(strength)/.071)
    fit['mixed']=(1.-blend)*J*fit['gain']+blend*measured*local
    fit['observed_delta']=actual
    fit['predicted_delta']=measured@ctrl
    return fit


def estimate(fit,geometry,observations,geo,kind,opt):
    effect=observations['values']['photo']
    weight=geo['weight']*observations['inside']*(~geo['held'])
    return solve(fit['mixed'],effect,weight,fit['usable'],opt['ridge'],opt['cut'][kind])


def combine(rows,opt=OPT):
    train=[r for r in rows if r['level']!=opt['held_level']]
    values=np.array([r['change'] for r in train])
    valid=np.array([r['usable'] for r in train],bool)
    group=np.array([r['sensor'] for r in train])
    solution=consensus(values,valid,opt['limit_mm'])
    types={}
    for signal in ['depth','normal']:
        mask=group==signal
        if not np.any(mask):
            raise ValueError('Missing independent observable')
        tests=valid[mask]
        # Require at least one successful response series for each observable.
        # Repeated crops of a single failed network cannot count as agreement.
        changes=values[mask]
        types[signal]=consensus(changes,tests,opt['limit_mm'])
    x,y=types['depth'],types['normal']
    usable=(solution['change']!=0)&(x['count']>0)&(y['count']>0)
    usable&=(x['median']*y['median']>0.)&(x['consistency']>.415)&(y['consistency']>.43)
    solution['change'][~usable]=0.
    solution.update(usable=usable,types=types)
    return solution


def limit(geo,coef,opt=OPT):
    from .bake import recompute,check_normals
    from .normal_prior import angles
    v,q,cam=(geo[k] for k in ('v','q','cam'))
    n=recompute(v,q)
    rays=(v-cam.origin)/cam.depth(v)[:,None]
    displacement=rays*(geo['basis']@coef)[:,None]
    maximum=np.max(np.linalg.norm(displacement,axis=1))
    amount=min(1.,opt['max_motion_mm']/max(maximum,1.e-12))
    for _ in range(16):
        target=(v+amount*displacement).astype('f')
        strain=angles(n,recompute(target,q))
        if np.max(strain)<=opt['max_angle'] and not check_normals(v,target.astype(v.dtype),q):
            break
        amount*=.84
    else:
        raise ValueError('No regular shape step')
    measure=np.linalg.norm(target-v,axis=1)
    return target,dict(fraction=amount,maximum_displacement_mm=measure.max(),
            rms_displacement_mm=np.sqrt(np.mean(measure**2)),active_vertices=int(np.sum(measure>.01)),
            max_angle_deg=strain.max(),projection_change_px=np.max(np.abs(cam.project(v)-cam.project(target))))


def fit(view,parent,root,opt=OPT):
    from . import david
    base,responses,schedule=acquisition(view,parent,root,opt)
    geo=domain(view,parent,opt)
    known=david.collect(responses,root/'controls',geo['xy'])
    real=david.collect(base,root/'training',geo['xy'])
    shapes=dict(depth=geo['basis'][geo['ids']],normal=norm_response(geo,opt))
    diagnostics=[]
    candidates=[]
    audit=root/'basis'
    audit.mkdir(exist_ok=True)
    for (name,_,_),records in known.items():
        for kind,J in shapes.items():
            if kind not in records['matched']:
                continue
            obs=channel(kind,geo,records)
            prediction=calibrate(obs,J,schedule,geo,opt)
            diagnostics.append(dict(model=name,sensor=kind,calibration=obs['alignment']['matched']
                if kind=='depth' else obs['alignment'],**{k:prediction[k] for k in
                ['gain','agreement','usable','independent_error','local_error','signal']}))
            np.savez_compressed(audit/(name+'_'+kind+'.npz'),
               difference=prediction['observed_delta'],inferred=prediction['predicted_delta'],
               measured=prediction['measured'].astype('f'),filtered=prediction['mixed'].astype('f'))
            for (net,level,mirror),take in real.items():
                if name!=net or level==opt['held_level']:
                    continue
                obs=channel(kind,geo,take)
                vector=estimate(prediction,J,obs,geo,kind,opt)
                candidates.append(dict(model=name,sensor=kind,level=level,mirror=mirror,change=vector,
                                       usable=prediction['usable'],calibration=obs['alignment']))
    consensus=combine(candidates,opt)
    target,limits=limit(geo,consensus['change'],opt)
    from .correct_surface import lip_section,section_stats
    from .bake import recompute
    lip=section_stats(lip_section(target,recompute(target,geo['q']),geo['q']))
    safety=(.004<lip['minimum'] and lip['maximum']<.151 and limits['projection_change_px']<.001)
    available=bool(safety and limits['maximum_displacement_mm']>=opt['minimum_step_mm'])
    write(root/'result.json',dict(source=digest(parent/'matched.png'),subject=parent.name,
        controls=diagnostics,options=opt,estimates=candidates,consensus=consensus,limits=limits,contact=lip,
        trusted=available,registered_skin_vertices=len(geo['ids']),held_vertices=int(geo['held'].sum()),
        caveat='Relative local monocular evidence calibrated on simulated shape changes. No measured profile.'))
    np.savez_compressed(root/'field.npz',target=target,xy=geo['xy'],ids=geo['ids'],weight=geo['weight'],
                        displacement=target-geo['v'],held=geo['held'])
    return read(root/'result.json')


def validation(geo,initial,output,affected,opt=OPT):
    results=[]
    for key,records in initial.items():
        name,scale,mirror=key
        if scale!=opt['held_level']:
            continue
        samples=dict(records,updated=output[key]['matched'])
        for kind in ('normal','depth'):
            if kind not in records['matched']:
                continue
            observation=channel(kind,geo,samples)
            w=geo['weight']*observation['inside']
            observed=observation['values']['photo']
            adjusted=observed-observation['values']['updated']
            if kind=='normal':
                observed=np.linalg.norm(observed,axis=1)
                adjusted=np.linalg.norm(adjusted,axis=1)
            held=geo['held']
            local=measure(observed,adjusted,w*affected,held,opt['cut'][kind])
            reference=measure(observed,adjusted,w,held,opt['cut'][kind])
            results.append(dict(model=name,sensor=kind,level=scale,mirrored=mirror,local=local,
               global_skin=reference,pixels=int(np.sum((affected*w>.08)&held)),gauge=observation['alignment']))
    return results


def verdict(records,opt=OPT):
    sensors={}
    support={}
    for signal in ['depth','normal']:
        rows=[r for r in records if r['sensor']==signal]
        if not rows:
            raise ValueError('Missing held-out channel')
        sensors[signal]=np.mean([r['local']['ratio'] for r in rows])
        for net in sorted(set(r['model'] for r in rows)):
            support[net+'_'+signal]=np.mean([r['local']['ratio'] for r in rows if r['model']==net])
    measured=np.mean(list(sensors.values()))
    broad=np.mean([r['global_skin']['ratio'] for r in records])
    ok=(measured<opt['relative_cutoff'] and max(sensors.values())<opt['sensor_limit'] and
        max(support.values())<opt['single_model_cap'] and broad<opt['fit_max_error'])
    return bool(ok),dict(relative=measured,models=support,sensors=sensors,global_skin=broad)


def assess(parent,folder,view,root,report,opt=OPT):
    from . import david
    from .feedback import load_rgb
    from .raster import sample
    from .regions import blur
    from .transport import LUMA
    geo=domain(view,parent,opt)
    photo=view['rgb'].astype('f')/255.
    old,new=[load_rgb(path/'matched.png',photo.shape[1::-1]) for path in (parent,folder)]
    ref=david.predict(view,dict(photo=view['rgb'],matched=old),root/'training')
    plan=dict(david.OPT,scales=[david.OPT['scales'][opt['held_level']]])
    trial=david.predict(view,dict(matched=new),report/'testing',plan)
    original=david.collect(ref,root/'training',geo['xy'])
    output={(k[0],opt['held_level'],k[2]):v for k,v in david.collect(
            trial,report/'testing',geo['xy']).items()}
    with np.load(root/'field.npz') as observations:
        step=observations['displacement'][geo['ids']]
    affected=smooth(np.linalg.norm(step,axis=1)/.22)
    tested=validation(geo,original,output,affected,opt)
    decision,scores=verdict(tested,opt)
    def luma(image):
        return sample(blur((photo-image)@LUMA,1.3*geo['scale']),geo['xy'])
    photometry=measure(luma(old),luma(new),geo['weight']*affected,geo['held'],.108)
    nose=read(folder/'weld.json') if (folder/'weld.json').exists() else {}
    secure=all(tip['valid'] for tip in nose.values())
    ok=decision and photometry['ratio']<opt['luma_tolerance'] and secure
    write(report/'scores.json',dict(accepted=bool(ok),records=tested,summary=scores,luminance=photometry,
       verified_rest=secure,qualification='Withheld from this update only. Recrops of one image are dependent.'))
    return bool(ok),dict(scores,luminance=photometry,nose_rest_contact=secure)


def recommendation(parent,view,root=BASE,opt=OPT):
    record=root/'result.json'
    if not record.is_file() or not (root/'field.npz').is_file():
        fit(view,parent,root,opt)
    result=read(record)
    if result['subject']!=parent.name or result['source']!=digest(parent/'matched.png') or result['options']!=opt:
        raise ValueError('Depth measurement and current parent differ')
    return result


def proposal(parent,folder,cfg,view):
    """Estimate regional displacement from paired local Microsoft DAViD predictions. Test depth and direction with actual Cycles renders of independent deformations. Re-bake the inherited height fields and reseat fibres and frames."""
    from .transfer_relief import deform
    result=recommendation(parent,view,BASE)
    if not result['trusted']:
        raise ValueError('Unqualified portrait depth estimate')
    revision=deform(parent,folder,cfg,view,BASE)
    cfg['quality']=OPT['samples']
    return dict(change_mm=result['consensus']['change'],qualified=result['consensus']['usable'],
        regions=list(OPT['modes']),limits=result['limits'],revision=revision,
        source=BASE.relative_to(CP).as_posix(),assumption=result['caveat'])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    return assess(parent,folder,selected()[0],BASE,folder/'crosscheck')


def main():
    import sys
    from .feedback import WORK
    from .surface_pass import search
    from .analyze_photos import selected
    from .saddle import UnsafeClearance
    parent=WORK/read(WORK/'annulus.json')['best']
    record=recommendation(parent,selected()[0],BASE)
    reason='' if record['trusted'] else 'No stable, collision-free depth correction on both held challenges'
    search(sys.modules[__name__],'annulus','depth_response','p125_depth',
           'front left45 right45 left90 right90 face bare_face',reason,errors=(UnsafeClearance,))


if __name__=='__main__':
    main()
