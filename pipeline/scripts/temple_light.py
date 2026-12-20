"""Measure temporal strand coverage through paired Cycles lighting at three physical cameras."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import temporal_transport as project,falloff as f
WORK=CP/'feedback'
OPT={**f.OPT,**read(ROOT/'configs/temple-light.json')}


def chart(opt=OPT):
    from scipy.linalg import hadamard
    return np.vstack([np.zeros(8),opt['amplitude']*hadamard(8)])


def derivative(matrix,responses):
    a=np.asarray(matrix)
    y=np.asarray(responses,dtype='d')
    if (a.shape!=(9,8) or len(y)!=9 or np.max(abs(a[0]))>1.e-12 or
        np.linalg.cond(a[1:])>4. or not np.isfinite(y).all()):
        raise ValueError('Invalid directional illumination series')
    return np.linalg.solve(a[1:],(y[1:]-y[0]).reshape(8,-1)).reshape((8,*y.shape[1:]))


def blends(area,p,r,opt=OPT):
    from .regions import smooth
    d=area['xy'][:,0]+opt['distance_mm'][0]
    h=p[:,0,1]
    active=area['w']*np.exp(-.5*((h-opt['centre_mm'])/opt['rise_width'])**2)
    centers=np.array(opt['locations_mm'])
    spread=np.array(opt['span_mm'])
    membership=np.exp(-.5*((d[:,None]-centers)/spread)**2)
    membership/=np.maximum(1.,membership.sum(1,keepdims=True))
    peak=np.exp(-.5*((d+6.5)/10.6)**2)*active
    a,b=opt['thin_mm']
    thick=smooth((r[:,0]-a)/(b-a))
    return dict(side=area['sign'],rad=membership*active[:,None],position=peak,thick=thick*peak)


def move(p,r,features,values,opt=OPT):
    v=np.asarray(values)
    if v.shape!=(8,) or not np.isfinite(v).all() or abs(v).max()>1.01:
        raise ValueError('Invalid temple photometric parameters')
    side=features['side']
    delta=v[4:7]*np.array(opt['shift'])*[side,-1.,1.]
    shift=features['position'][:,None]*delta
    peak=opt['max_shift_mm']
    shift*=peak/np.maximum(np.linalg.norm(shift,axis=1,keepdims=True),peak)
    span=np.linspace(0.,1.,p.shape[1])
    q=p+shift[:,None,:]*span[None,:,None]
    k=opt['power']*(features['rad']@v[:4]-.87*features['thick']*v[-1])
    radius=r[:,0]*np.exp(np.clip(k,-.75,.66))
    gain=np.where(np.abs(k)<1.e-10,1.,np.clip(radius,*opt['width_mm'])/r[:,0])
    return q.astype(p.dtype),(r*gain[:,None]).astype(r.dtype)


def gentle(values):
    from scipy.optimize import isotonic_regression
    a=isotonic_regression(values,increasing=True).x
    b=np.pad(a,(1,1),mode='edge')
    return .21*b[:-2]+.58*b[1:-1]+.21*b[2:]


def trust(before,after,values,opt=OPT):
    return f.preserved(before,after,opt) and values[1]<values[0]*opt['guard']['improve']


def registry(src,opt=OPT):
    from .coverage import read_hair
    p,r=read_hair(src,'scalp')
    area=f.domain(p,opt['sign'],opt)
    ids=area['ids']
    return area,p[ids],r[ids],len(p)


def layout(src,lab,modes,opt=OPT):
    from .anchor import Contact,stats
    path=lab/'motion.npz'
    report=lab/'motion.json'
    options=dict(opt,axes=opt['options'],options=np.asarray(modes).tolist())
    scene=digest(src/'portrait.blend')
    if report.is_file():
        doc=read(report)
        if (doc['scene']!=scene or doc['options']!=options or doc['digest']!=digest(path)):
            raise ValueError('Different temple illumination series')
        return doc
    area,p,r,n=registry(src,opt)
    scalp=Contact.surface(CP/read(src/'params.json')['material']['bake_dir'])
    weights=blends(area,p,r,opt)
    positions,radii,records=[],[],[]
    for j,variant in enumerate(modes):
        q,t=move(p,r,weights,variant,opt)
        end=scalp.distance(q[:,-1])[0]
        delta=np.linalg.norm(q[:,-1]-p[:,-1],axis=1)
        stem=p[:,-1]-p[:,0]
        shape=q[:,-1]-q[:,0]
        l=np.linalg.norm(stem,axis=1)
        k=np.linalg.norm(shape,axis=1)
        cosine=(stem*shape).sum(1)/np.maximum(.0001,l*k)
        skip=(end<opt['tip_floor'])|(cosine<.845)|(k<l*.68)|(k>l*1.47)
        q[skip]=p[skip]
        t[skip]=r[skip]
        check=stats(scalp.distance(q[:,[0,-1]])[0])
        if (check['unattached'] or check['submerged_tips'] or
              not np.array_equal(q[:,0],p[:,0]) or delta.max()>opt['max_shift_mm']+1.e-5):
            raise f.Weak('A candidate missed the scalp')
        if j==0 and (not np.array_equal(q,p) or not np.array_equal(t,r)):
            raise ValueError('A lamp control changed the reference')
        distribution=f.density(area,q,t,opt)
        reversal=f.flare(distribution)
        positions.append(q)
        radii.append(t)
        records.append(dict(reversal=reversal,cutoff=int(skip.sum()),contacts=check,peak_mm=delta.max()))
    lab.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(path,points=np.stack(positions),radii=np.stack(radii),ids=area['ids'])
    write(report,dict(file=path.relative_to(CP).as_posix(),digest=digest(path),initial=n,
               options=options,sign=area['sign'],records=records,source=src.name,scene=scene))
    print('Hair reversals',np.round([v['reversal'] for v in records],5),flush=True)
    return read(report)


def frontal(src,lab,view,opt=OPT):
    doc=layout(src,lab,chart(opt),opt)
    return f.exposure(src,lab/'front',view,doc,list(range(len(doc['records']))),opt['samples'],opt['seed'])


def side(src,path,info,cam,opt=OPT,cpu=False):
    from .runtime import blender
    from .production_batches import on
    cfg=path/'request.json'
    modes=list(range(len(info['records'])))
    plan=dict(sha=digest(src/'portrait.blend'),motion=info,modes=modes,view=cam,
             size=opt['chart_size'],samples=opt['spp'],seed=opt['angle_seed'],
             program=[digest(ROOT/'scripts'/(f+'.py')) for f in ['probe_temporal_transport',
                       'probe_hair_profile','render','publish','studio']])
    if not cfg.is_file():
        write(cfg,plan)
    if read(cfg)!=plan:
        raise ValueError('Different lateral chart request')
    doc=path/'profiles.json'
    if not doc.exists():
        blender('Side response '+cam,'probe_temporal_transport',path,file=src/'portrait.blend',
                   log=path/'cycles.log')
    proof=read(doc)
    if (proof['input']!=digest(cfg) or len(proof['images'])!=len(modes) or
                  proof['positions']!=digest(path/'positions.npz')):
        raise ValueError('Missing side response evidence')
    if len({r['device'] for r in proof['images']})!=1:
        if cpu:
            raise ValueError('No matched angular measurements')
        with on('CPU'):
            return side(src,path/'cpu',info,cam,opt,True)
    for j,entry in enumerate(proof['images']):
        if (entry['mode']!=j or entry['pose']['index']!=j or
                entry['sha']!=digest(path/f'{j:03d}.png')):
            raise ValueError('Incorrect radiance stage')
    return path


def inspect(src,lab,view,opt=OPT):
    doc=layout(src,lab,chart(opt),opt)
    arms='right' if doc['sign']<0 else 'left'
    return [side(src,lab/(arms+k),doc,arms+k,opt) for k in ['45','90']]


def term(key,series,target,weight,scale,photo,opt):
    values=np.asarray(series,dtype='d')
    w=np.broadcast_to(weight,values.shape[1:])
    if not np.isfinite(w).all() or not np.isfinite(target).all() or w.min()<0 or w.max()<=0:
        raise ValueError('Invalid spatial constraints')
    take=w>0.
    factor=scale*np.sqrt(w[take]/w.sum())
    jac=derivative(chart(opt),values)
    return dict(label=key,jacobian=jac[:,take].T*factor[:,None],
             desired=(target-values[0])[take]*factor,photo=bool(photo))


def observations(series,target,opt=OPT):
    from .gloss import mean
    use=target['w']*(~target['test'])
    px=target['px']
    def features(img):
        img=np.where(use>0,img,0.).astype('f')
        tone=mean(img,use,4.21*px)
        high=img-mean(img,use,.86*px)
        detail=np.sqrt(mean(high**2,use,4.54*px)+1.e-5)
        return tone,detail
    tone,detail=zip(*(features(y) for y in series))
    a,b=features(target['photo'])
    s,t,_=opt['normalizer']
    return [term('front tone',tone,a,use,1./s,True,opt),
            term('front texture',detail,b,use,opt['detail_weight']/t,True,opt)]


def profiles(light,contrast,name,opt=OPT):
    a=np.asarray(light)
    b=np.asarray(contrast)
    if a.ndim!=2 or b.shape!=a.shape or a.shape[1]<8:
        raise ValueError('Insufficient profile support')
    tone=gentle(a[0])
    slope=np.diff(tone)
    smooth=-gentle(-b[0])
    lum=opt['brightness_weight']/opt['normalizer'][2]
    return [term(name+' brightness',a,tone,1.,lum,False,opt),
            term(name+' transition',np.diff(a,axis=1),slope,1.,opt['smoothing']*lum,False,opt),
            term(name+' contrast',b,smooth,1.,opt['detail_weight']/opt['normalizer'][1],False,opt)]


def solve(terms,priority,opt=OPT):
    from scipy.optimize import lsq_linear
    if not terms or priority<=0.:
        raise ValueError('Empty radiometry')
    weights=[priority if t['photo'] else opt['angular']['coefficient'] for t in terms]
    jac=np.vstack([w*t['jacobian'] for w,t in zip(weights,terms,strict=True)])
    y=np.hstack([w*t['desired'] for w,t in zip(weights,terms,strict=True)])
    solve=lsq_linear(np.vstack([jac,np.eye(8)*opt['penalty']]),np.r_[y,np.zeros(8)],
                     bounds=(-.98,.98),method='bvls')
    if not solve.success or not np.isfinite(solve.x).all():
        raise f.Weak('Unstable estimates of radiometric response')
    norms=[dict(label=t['label'],photo=t['photo'],baseline=np.linalg.norm(t['desired']),
                predicted=np.linalg.norm(t['jacobian']@solve.x-t['desired'])) for t in terms]
    return dict(priority=priority,solution=solve.x,rank=int(np.linalg.matrix_rank(jac)),
          singular=np.linalg.svd(jac,compute_uv=False),errors=norms)


FIT=read(ROOT/'configs/temple-fit.json')


def band_constraints(values,opt=OPT):
    light=np.asarray(values,dtype='d')
    if light.ndim!=2 or light.shape[1]<8:
        raise ValueError('Cannot measure shadow reversal')
    jac=derivative(chart(opt),light).T
    i,j=np.triu_indices(light.shape[1],1)
    return light[0,i]-light[0,j],jac[i]-jac[j]


def shadows(angles,solution):
    return np.array([max(0.,(b+a@solution).max()) for b,a in angles])


def refine(terms,angles,priority,prior,factor,ratio,opt=OPT,fit=FIT):
    from scipy.optimize import minimize
    weights=[priority if t['photo'] else opt['angular']['coefficient'] for t in terms]
    a=np.vstack([w*t['jacobian'] for w,t in zip(weights,terms,strict=True)])
    b=np.hstack([w*t['desired'] for w,t in zip(weights,terms,strict=True)])
    # The angular differences are locally affine. Evaluate the exact nonlinear
    # area of the modified shafts on every step of the constrained solve.
    q=a.T@a+fit['ridge']*np.eye(8)
    c=a.T@b
    initial=prior(np.zeros(8))
    limit=shadows(angles,np.zeros(8))*ratio+fit['tolerance']
    def constraints(v):
        return np.r_[(initial*factor-prior(v))*18.,(limit-shadows(angles,v))*84.]
    radius=fit['bounds']
    result=minimize(lambda v:v@q@v-2.*v@c,fit['initial'],jac=lambda v:2.*(q@v-c),
            bounds=[(-radius,radius)]*8,method='SLSQP',
            options=dict(eps=fit['eps'],maxiter=fit['steps'],ftol=1.e-6),
            constraints=[dict(type='ineq',fun=constraints)])
    v=result.x
    passed=np.isfinite(v).all() and constraints(v).min()>-2.e-4
    return dict(solution=v,admissible=bool(passed),prior=prior(v),angular=shadows(angles,v),
        cost=result.fun,steps=result.nit,message=result.message,success=bool(result.success),
        maximum_coverage=initial*factor,maximum_shadow=limit,front_weight=priority)


def calibration(src,lab,view,opt=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    from .hair_profile import trace
    from .regions import blur
    from .transport import LUMA
    scores=frontal(src,lab,view,opt)
    paths=inspect(src,lab,view,opt)
    front=lab/'front'
    control=read(front/'metrics.json')
    direct=next(path for path in [front,front/'cpu'] if (path/'series.json').is_file()
                and digest(path/'series.json')==control['sha'])
    item=next(x for x in f.tc.targets(view) if x['sign']==opt['sign'])
    table=np.stack([load_rgb(direct/f'{i:03d}.png')[item['area']]@LUMA for i in range(len(scores))])
    terms=observations(table,item,opt)
    area,p,r,_=registry(src,opt)
    offset=area['xy'][:,0]+opt['distance_mm'][0]
    weight=area['w']*np.exp(-.5*((p[:,0,1]-62.)/7.6)**2)
    with np.load(lab/'motion.npz') as reg:
        if not np.array_equal(area['ids'],reg['ids']):
            raise ValueError('Incorrect projection for selected groom')
    side_data={}
    for path in paths:
        proof=read(path/'profiles.json')
        cam=read(path/'request.json')['view']
        x,y,right,bottom=proof['rect']
        with np.load(path/'positions.npz') as z:
            xy=z['xy']
        images,rows=[],[]
        for j in range(len(scores)):
            frame=load_rgb(path/f'{j:03d}.png')
            gray=frame@LUMA
            row=trace(gray,xy,offset,weight)
            row['contrast']=trace(np.abs(gray-blur(gray,1.75)),xy,offset,weight)['light']
            rows.append(row)
            images.append(frame[y:bottom,x:right])
        png(path/'chart.png',np.vstack([np.hstack(images[i:i+3]) for i in range(0,9,3)]))
        terms+=profiles([r['light'] for r in rows],[r['contrast'] for r in rows],cam,opt)
        side_data[cam]=dict(source=digest(path/'profiles.json'),measurements=rows)
        print('Profile shadow',cam,np.round([r['shadow'] for r in rows],5),flush=True)
    fits=[solve(terms,priority,opt) for priority in opt['evidence']]
    if any(rec['rank']<8 for rec in fits):
        raise f.Weak('Radiometric controls were not separable')
    features=blends(area,p,r,opt)
    def prior(v):
        q,t=move(p,r,features,v,opt)
        return f.flare(f.density(area,q,t,opt))
    angles=[band_constraints([t['light'] for t in rec['measurements']],opt) for rec in side_data.values()]
    limits=[refine(terms,angles,weight,prior,cap,shadow,opt) for weight,cap,shadow in zip(
        opt['evidence'],FIT['coverage_factors'],FIT['shadow_factors'],strict=True)]
    modes=[np.zeros(8)]
    modes.extend(scale*fit['solution'] for fit in limits if fit['admissible'] for scale in opt['trial_mix'])
    path=lab/'inverse.json'
    write(path,dict(calibration=digest(lab/'motion.json'),front=control['sha'],side=side_data,
        training_pixels=int(np.count_nonzero((item['w']>0.)&~item['test'])),fits=fits,limits=limits,fit_settings=FIT,modes=modes,
        caveat='Only frontal tones come from a measured photograph. Smooth side falloff is inferred.'))
    print('Radiometric solutions',np.round([t['solution'] for t in fits],3),flush=True)
    print('Constrained candidates',[(r['prior'],r['angular'],r['admissible']) for r in limits],flush=True)
    if len(modes)==1:
        raise f.Weak('No feasible joint temple estimate')
    return modes


def predict(src,lab,view,opt=OPT):
    pad=lab.parent.parent/'calibration'/src.name
    modes=calibration(src,pad,view,opt)
    info=layout(src,lab,modes,opt)
    scores=f.exposure(src,lab/'front',view,info,list(range(len(modes))),opt['samples'],opt['seed']+547)
    return scores


def study(src,lab,view,opt=OPT):
    scores=predict(src,lab,view,opt)
    report=lab/'motion.json'
    info=read(report)
    inverse=lab.parent.parent/'calibration'/src.name/'inverse.json'
    values=[z['reversal'] for z in info['records']]
    mode=project.rank(scores,values,opt)
    result=dict(source=digest(report),initial=scores,priors=values,selected=mode,verified=False,
                calibration=digest(inverse))
    print('Front decision',mode,flush=True)
    if mode:
        check=f.exposure(src,lab/'check',view,info,[0,mode],opt['confirm_samples'],opt['seed']+924)
        pair=[values[0],values[mode]]
        result.update(secondary=check,front_ok=trust(scores[0],scores[mode],pair,opt) and trust(*check,pair,opt))
        arm='right' if info['sign']<0 else 'left'
        cameras=[arm+'45',arm+'90']
        rows=[project.angle(src,lab/cam,info,cam,mode,opt) for cam in cameras]
        result.update(cameras=cameras,angular=rows,angular_ok=project.angular_pass(rows,opt))
        result['verified']=bool(result['front_ok'] and result['angular_ok'])
    write(lab/'decision.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Estimate the response of individual hairs to coverage changes with eight directions at three angles. Require repeatable results under independent seeds and untouched frontal pixels."""
    from .coverage import read_hair
    from .lash_fit import revise
    from .shaft_flow import variant
    src=WORK/read(WORK/'temporal_transport.json')['best']
    if digest(parent/'delta.npy')!=digest(src/'delta.npy'):
        raise f.Weak('Scalp changed after temporal calibration')
    reg=read_hair(src,'scalp')
    lab=folder/'shape'/src.name
    result=study(src,lab,view)
    if not result['verified']:
        raise f.Weak('Inferred temple falloff did not pass all frontal and relit checks')
    doc=read(lab/'motion.json')
    mode=result['selected']
    def adjust(key,p,r):
        if key!='scalp':
            return p,r,None
        if not np.array_equal(reg[0],p) or not np.array_equal(reg[1],r):
            raise f.Weak('Temple fibres have changed')
        with np.load(CP/doc['file']) as data:
            q,t=variant(p,r,data,mode)
        if not np.array_equal(q[:,0],p[:,0]):
            raise ValueError('Lateral radiometric fit moved individual hair anchors')
        return q,t,doc['records'][mode]
    proof=revise(parent,folder,cfg,adjust)
    cfg['native']=dict(shaft_flow=dict(source=doc,mode=mode,expected=cfg['hair_variant']))
    return dict(diagnostics=proof['diagnostics'],source=src.name,options=doc['options']['options'][mode],
        tests=result,evidence=digest(lab/'decision.json'),
        limitation='Profile tint, length and coverage beyond the captured silhouette are inferred.')


def criterion(parent,folder,before,after):
    info=read(folder/'changes.json')['updates']
    path=folder/'calibration'/info['source']/'inverse.json'
    result=info['tests']
    if (digest(path)!=result['calibration'] or not project.angular_pass(result['angular'],OPT)
              or read(path)['calibration']!=digest(path.parent/'motion.json')):
        raise ValueError('Unverified radiometric chart')
    return project.criterion(parent,folder,before,after)


def main():
    from .revision import search
    return search('lid_coherence','temple_light','p204_taper',proposal,criterion,
                'front face left45 right45 left90 right90 back',errors=(f.Weak,f.tc.Weak))


if __name__=='__main__':
    main()
