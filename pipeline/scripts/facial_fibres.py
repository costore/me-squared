"""Independent physical probes and common-view validation of the two facial grooms."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from .strand_balance import OPT,WORK,Weak
from .transport import LUMA


def dose(p,r,c,ids,controls):
    scale,tone=controls
    width,pigment=r.copy(),c.copy()
    width[ids]*=scale
    pigment[ids]=np.clip(c[ids]+tone,0.,1.)
    if np.min(width)<=0 or np.max(width)>.098 or not np.isfinite(width).all():
        raise ValueError('Invalid probe calibre')
    return p,width,pigment


def store(lab,index,key,p,r,c,roots,info):
    if (key not in ('brows','beard') or p.shape!=(len(c),r.shape[-1],3) or r.shape!=p.shape[:2]
           or not np.array_equal(roots,p[:,0]) or np.min(c)<0 or np.max(c)>1 or r.min()<=0 or r.max()>.098
           or not all(np.isfinite(u).all() for u in (p,r,c))):
        raise ValueError('Different follicle positions or invalid hair values')
    path=lab/f'{index:03d}.npz'
    lab.mkdir(parents=True,exist_ok=True)
    state={k:np.asarray(v,'f') for k,v in [('p',p),('r',r),('c',c)]}
    if not path.is_file():
        temp=path.with_suffix('.partial.npz')
        np.savez_compressed(temp,**state)
        temp.replace(path)
    with np.load(path) as z:
        if not all(np.array_equal(z[k],v) for k,v in state.items()):
            raise ValueError('Probe values have changed')
    return dict(file=path.relative_to(CP).as_posix(),sha=digest(path),key=key,info=info)


def split(w,px,opt=OPT):
    y,x=np.mgrid[:w.shape[0],:w.shape[1]]
    cell=max(3,int(round(opt['fit']['hold']*px)))
    return (x//cell+3*(y//cell))%5==1


def errors(ctx,render,opt=OPT):
    from .strand_bundle import residual
    from .beard_cut import discrepancy
    photo=ctx['photo']
    results={}
    for k,field in [('fit',~ctx['held']),('held',ctx['held'])]:
        w=field*ctx['primary']
        score=discrepancy(photo,render,w,ctx['px'])
        val=residual(render-photo,w,ctx['px'],opt)[0]/w.sum()
        results[k]=dict(score,energy=val)
    return results


def region(view,key,opt=OPT):
    if key=='beard':
        from .beard_cut import domain
        rect,layers,_,px=domain(view)
        w=sum(layers.values())
    elif key=='brows':
        from .coded_fibres import supports
        from .regions import masks,inflate
        weights,px=supports(view,key)
        frame=inflate(masks(view)['frame'],2.4*px)
        weights=weights*(1.-frame)
        y,x=np.where(weights>.003)
        if not len(x):
            raise Weak('No visible brows')
        h,n=weights.shape
        d=int(np.ceil(opt['pad']*px))
        rect=list(map(int,(max(0,x.min()-d),max(0,y.min()-d),min(n,x.max()+d+1),min(h,y.max()+d+1))))
        a,b,u,v=rect
        w=weights[b:v,a:u]
        boundary=w.shape[1]//2
        layers=dict(first=w*(np.arange(w.shape[1])<boundary),second=w*(np.arange(w.shape[1])>=boundary))
    else:
        raise ValueError('Unknown facial groom')
    a,b,u,v=rect
    photo=view['rgb'][b:v,a:u].astype('f')/255.@LUMA
    return dict(key=key,rect=rect,primary=w,px=px,held=split(w,px,opt),photo=photo,parts=layers,
                crop=np.s_[b:v,a:u])


def geometry(src,view,key,opt=OPT):
    from .coverage import read_hair
    from .raster import sample
    from .camera import Camera
    from .anchor import Contact
    from .regions import smooth
    cfg=read(src/'params.json')
    if any(cfg['camera'].get(k)!=v for k,v in [('zoom',1.),('shift_x',0.),('shift_y',0.)]):
        raise Weak('Unexpected off-axis registration')
    style=cfg['optical_scene']['filament'][key]
    if digest(CP/style['file'])!=style['sha']:
        raise ValueError('Filament pigment changed')
    c=np.load(CP/style['file'])
    p,r=read_hair(src,key)
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    ctx=region(view,key,opt)
    xy=cam.project(p)-.5-np.asarray(ctx['rect'][:2])
    h,w=ctx['primary'].shape
    visible=(xy[...,0]>1)&(xy[...,0]<w-1)&(xy[...,1]>1)&(xy[...,1]<h-1)
    coverage=(sample(ctx['primary'],xy)*visible).mean(1)
    index=np.flatnonzero((coverage>opt['min_overlap'])&(p[:,0,2]>22.))
    if index.size<opt['fit_minimum']:
        raise Weak('Insufficient visible roots')
    surface=Contact.surface(CP/cfg['material']['bake_dir'])
    height,normal=surface.distance(p[index])
    cosine=np.sum(normal[:,0]*(cam.origin-p[index,0]),1)/np.linalg.norm(cam.origin-p[index,0],axis=-1)
    valid=(cosine>.18)&(height[:,-1]>.045)
    ids=index[valid]
    if len(ids)<opt['fit_minimum']:
        raise Weak('No confident visible shaft tips')
    radii=r[ids]
    exposed=smooth((height[valid]+radii)/(2.*radii))
    diam=2.*radii*cam.f/cam.depth(p[ids])*np.maximum(.014,exposed)
    ctx.update(p=p,r=r,c=c,roots=p[:,0],cam=cam,ids=ids,mass=coverage[ids],xy=xy[ids],d=diam,surface=surface)
    return ctx


def controls(ctx,lab,opt=OPT):
    rows=[]
    for i,mode in enumerate(opt['probes']):
        x=dose(ctx['p'],ctx['r'],ctx['c'],ctx['ids'],mode)
        rows.append(store(lab,i,ctx['key'],*x,ctx['roots'],dict(controls=[mode[0]-1.,mode[1]])))
    return rows


def expose(src,lab,view,ctx,steps,seed,samples,cpu=False):
    from .optical_series import check
    from .waterline import border
    from .runtime import blender
    import os
    scene=src/'portrait.blend'
    f=lab/'plan.json'
    size=list(view['rgb'].shape[1::-1])
    settings=dict(model=digest(scene),resolution=size,key=ctx['key'],trials=steps,samples=samples,
                  seed=seed,border=list(border(ctx['rect'],size)),box=ctx['rect'])
    if not f.is_file():
        write(f,settings)
    if read(f)!=settings:
        raise ValueError('Different facial fibre exposure')
    status=lab/'series.json'
    if not status.is_file():
        blender('Fibre projection '+ctx['key'],'probe_facial_fibres','study',lab,file=scene,log=lab/'cycles.log')
    if check(lab,read(status)):
        return lab
    if cpu:
        raise ValueError('Comparison requires one device')
    prev=os.environ.get('PORTRAIT_DEVICE')
    try:
        os.environ['PORTRAIT_DEVICE']='CPU'
        return expose(src,lab/'cpu',view,ctx,steps,seed,samples,True)
    finally:
        if prev is None:
            os.environ.pop('PORTRAIT_DEVICE',None)
        else:
            os.environ['PORTRAIT_DEVICE']=prev


def capture(src,lab,view,key='beard',opt=OPT):
    ctx=geometry(src,view,key,opt)
    steps=controls(ctx,lab/'calibration',opt)
    print(key,'Measurable strands',len(ctx['ids']),ctx['rect'],flush=True)
    path=expose(src,lab/'measurement',view,ctx,steps,opt['seed'],opt['samples'])
    return dict(folder=path,scene=src.name,profiles=len(steps),active=len(ctx['ids']))


def acceptable(ref,test,part,opt=OPT):
    g=opt['gates']
    return (all(test[k]<ref[k]*cap for k,cap in [('energy',g[part]),('loss',g['structure']),
               ('tone',g['tone']),('detail',g['detail'])])
            and test['texture']<=g['excess']*ref['texture']+.00025)


def propose(rows,opt=OPT):
    baseline=rows[0]['fit']
    def cost(i):
        fit=rows[i]['fit']
        return .68*fit['energy']/baseline['energy']+.32*fit['loss']/baseline['loss']
    eligible=[i for i,r in enumerate(rows[1:],1) if acceptable(baseline,r['fit'],'fit',opt)]
    return min([0]+eligible,key=cost)


def better(a,b,opt=OPT):
    return all(acceptable(a[part],b[part],part,opt) for part in ('fit','held'))


def calibration(ctx,observations,opt=OPT):
    from . import strand_balance as b
    from .regions import smooth,blur
    g=b.quadrature(ctx['xy'],ctx['d'],opt)
    t=b.extinction(g,np.zeros((len(ctx['ids']),2)),ctx['primary'].shape)
    test=np.array(opt['probes'])
    a,h=b.calibrate(t,observations[:4],test[:4],ctx['px'],opt)
    ref=observations[0]
    predicted=np.stack([b.prediction(t,a,h,mode) for mode in test[4:]])
    actual=observations[4:]-ref
    wt=ctx['primary']
    mean=lambda x:float(np.average(x,weights=wt))
    error=abs(predicted-actual).mean(0)
    initial=mean(abs(actual).mean(0))
    power=smooth((abs(a)+.082*h-.009)/opt[ctx['key']]['signal'])
    confidence=power*smooth((.069-blur(error,2.61*ctx['px']))/.052)
    coverage=mean(confidence)
    reduction=1.-mean(error)/max(1.e-8,initial)
    if (coverage<opt[ctx['key']]['coverage'] or initial<.0012 or reduction<=0. or
            not np.isfinite(error).all()):
        raise Weak('The two reserved lighting controls do not predict the measured change')
    report=dict(coverage=coverage,reduction=reduction,error=mean(error),start=initial,
         abs_light=mean(abs(a)),return_light=mean(h),samples=len(ctx['ids']),
         held=[dict(prediction=mean(abs(y)),signal=mean(abs(x)),mae=mean(abs(x-y)))
                  for x,y in zip(actual,predicted,strict=True)])
    values=dict(coded=g,tau=t,absorption=a,reflectance=h,base=ref,photo=ctx['photo'],px=ctx['px'],
                weight=wt*confidence*(~ctx['held']))
    return values,report


def plates(folder,count,ctx):
    from .feedback import load_rgb
    return np.stack([load_rgb(folder/f'{i:03d}.png')[ctx['crop']]@LUMA for i in range(count)])


def variants(ctx,x,lab,opt=OPT):
    from .strand_balance import apply
    from .beard_cut import clearance
    ids=ctx['ids']
    p=ctx['p']
    active=np.zeros(len(p),bool)
    active[ids]=True
    rows=[]
    surf=ctx['surface']
    before=surf.distance(p[ids])[0]
    for i,levels in enumerate(opt['doses']):
        q,r,c=apply(p,ctx['r'],ctx['c'],ids,x,levels,ctx['cam'])
        if levels[0]>0.:
            q,proof=clearance(q,surf,active,opt['tip_floor'])
            dis=surf.distance(q[ids])[0]
            change=np.linalg.norm(q[ids,-1]-p[ids,-1],axis=1)
            # Do not introduce new skin crossings while matching an isolated stroke.
            reverted=(change>1.34*opt[ctx['key']]['span_mm'])|((dis<-.021)&(before>.016)).any(1)
            q[ids[reverted]]=p[ids[reverted]]
            proof.update(reverted=int(reverted.sum()))
        else:
            q=p.copy()
            proof=dict(fixed=0,reverted=0)
        shift=np.linalg.norm(q[:,-1]-p[:,-1],axis=-1)
        if not np.array_equal(q[:,0],p[:,0]):
            raise ValueError('A root moved during the contact correction')
        info=dict(controls=levels,contact=proof,n=len(ids),displaced=int((shift>.002).sum()),
             max_mm=float(shift.max()),mean_mm=float(shift[ids].mean()),
             radii_changed=int((abs(r-ctx['r']).max(1)>1.e-6).sum()),
             pigment_changed=int((abs(c-ctx['c'])>1.e-6).sum()))
        rows.append(store(lab,i,ctx['key'],q,r,c,p[:,0],info))
    return rows


def estimate(src,lab,view,key='beard',opt=OPT):
    from . import strand_balance as b
    import cv2 as cv
    cv.setNumThreads(4)
    ctx=geometry(src,view,key,opt)
    steps=controls(ctx,lab/'calibration',opt)
    pack=expose(src,lab/'measurement',view,ctx,steps,opt['seed'],opt['samples'])
    measured=plates(pack,len(steps),ctx)
    model,report=calibration(ctx,measured,opt)
    print('Reserved controls',report,flush=True)
    x,detail=b.solve(ctx,model,opt)
    print('Field update',detail,flush=True)
    test=variants(ctx,x,lab/'controls',opt)
    record=dict(treatments=test,measured=report,scene=digest(src/'portrait.blend'),fit=detail,
         calibration=digest(pack/'series.json'),version=src.name,settings=opt)
    write(lab/'solution.json',record)
    return record


def evaluate(src,folder,view,ctx,choices,samples,seed,opt=OPT):
    path=expose(src,folder,view,ctx,choices,seed,samples)
    results=[]
    for i,img in enumerate(plates(path,len(choices),ctx)):
        row=errors(ctx,img,opt)
        print('Curve proof',i,np.round([r[k] for r in row.values() for k in ('energy','loss','texture','tone')],6),flush=True)
        row['zones']={k:errors(dict(ctx,primary=w),img,opt) for k,w in ctx['parts'].items()
                          if (w*ctx['held']).sum()>76 and (w*(~ctx['held'])).sum()>76}
        results.append(row)
    return dict(records=results,measurement=digest(path/'series.json'),backend=read(path/'series.json')[0]['device'])


def study(src,lab,view,key='beard',opt=OPT):
    solution=lab/'solution.json'
    if not solution.exists():
        estimate(src,lab,view,key,opt)
    record=read(solution)
    if (record['settings']!=opt or record['scene']!=digest(src/'portrait.blend')
            or record['treatments'][0]['key']!=key):
        raise ValueError('Different grooming study')
    steps=record['treatments']
    ctx=region(view,key,opt)
    preview=evaluate(src,lab/'proof',view,ctx,steps,opt['preview_samples'],opt['seed']+1,opt)
    rows=preview['records']
    selected=propose(rows,opt)
    first=bool(selected and better(rows[0],rows[selected],opt))
    result=dict(selected=selected,key=key,initial=preview,first=first,verified=False)
    write(lab/'preview.json',result)
    if first:
        extra=evaluate(src,lab/'control',view,ctx,[steps[0],steps[selected]],
                               opt['check_samples'],opt['seed']+2,opt)
        check=better(*extra['records'],opt)
        result.update(followup=extra,verified=check)
    write(lab/'decision.json',result)
    return dict(selected=selected,fit=first,passed=result['verified'])


def brow_study(src,lab,view):
    return study(src,lab,view,'brows')


def approved(lab,key):
    doc=read(lab/'decision.json')
    if doc['key']!=key:
        raise ValueError('Another groom was tested')
    if not doc['verified']:
        raise Weak('Other pixels or a second seed rejected the proposed '+key+' changes')
    i=doc['selected']
    candidates=doc['initial']['records']
    if (i==0 or propose(candidates)!=i or not better(candidates[0],candidates[i]) or
            not better(*doc['followup']['records'])):
        raise ValueError('Inconsistent validation record')
    choice=read(lab/'solution.json')['treatments'][i]
    if choice['key']!=key:
        raise ValueError('Mismatch between geometry and measurements')
    return choice


def proposal(parent,folder,cfg,view):
    """Jointly estimate optical diameter, tip direction and reflectance with fixed follicles and per-zone controls. Confirm the choice on other image blocks and a new Cycles seed."""
    from . import beard_cut,brow_scatter
    key={'p180_whisker':'beard','p181_arch':'brows'}[folder.name]
    lab=folder/'fit'/parent.name
    study(parent,lab,view,key)
    chosen=approved(lab,key)
    if digest(CP/chosen['file'])!=chosen['sha']:
        raise ValueError('Groom changed after validation')
    if key=='beard':
        beard_cut.persist(folder,cfg,chosen)
    else:
        import copy
        state=copy.deepcopy(cfg['optical_scene']['detailed'])
        with np.load(CP/chosen['file']) as z:
            brow_scatter.persist(folder,cfg,z['p'],z['r'],z['c'],brow_scatter.finish(cfg,0.))
        cfg['optical_scene']['detailed']=state
    cfg['native']=dict(facial_fibres=chosen)
    return dict(key=key,change=chosen['info'],calibration=digest(lab/'solution.json'),
                verification=digest(lab/'decision.json'),warning='Individual fibre identities are inferred.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .feedback import load_rgb
    key=read(folder/'changes.json')['updates']['key']
    ctx=region(selected()[0],key)
    a,b=[errors(ctx,load_rgb(dst/'matched.png')[ctx['crop']]@LUMA) for dst in (parent,folder)]
    part=read(folder/'prepared.json')['statistics']
    if part['sha']!=approved(folder/'fit'/parent.name,key)['sha'] or part['root_error_mm']>.00020:
        raise ValueError('Unexpected native facial hair treatment')
    info=consistency(parent,folder,before,after,[key,'eyes' if key=='brows' else 'lips','skin','head'])
    g=OPT['gates']
    ok=(better(a,b) and info['dino'][1]<info['dino'][0]*g['dino'] and
        info['regional'][1,0]<info['regional'][0,0]*g['local'] and
        info['aligned'][1]>info['aligned'][0]-g['aligned'] and
        info['delta_e'][1,0]<info['delta_e'][0,0]+g['delta'])
    return bool(ok),dict(previous=a,updated=b,observed=part,**info)


def prepare(parent,folder,view):
    from . import revision
    from .polish import candidate
    from .runtime import blender
    f=folder/'changes.json'
    if not f.exists():
        _,cfg=candidate(parent,folder.name)
        if not cfg.get('native'):
            raise Weak('No previous optical record')
        cfg.setdefault('inherited',[]).append(cfg.pop('native'))
        detail=proposal(parent,folder,cfg,view)
        write(folder/'params.json',cfg)
        write(f,dict(parent=parent.name,previous_loss=read(parent/'metrics.json')['loss'],
                    updates=detail,rationale=proposal.__doc__))
    req=revision.request(parent,folder)
    if not revision.reusable(folder,req):
        if (folder/'scene.json').is_file():
            raise ValueError('Stale curve projection')
        blender(folder.name+'-prepare','probe_facial_fibres','prepare',folder,
                file=parent/'portrait.blend',log=folder/'prepare.log')
    if not revision.reusable(folder,req) or read(folder/'prepared.json')['operations']!=['facial_fibres']:
        raise ValueError('Native Curves edit not confirmed')


def run(initial,selector,name,key):
    from .analyze_photos import selected
    from .revision import search
    from .beard_cut import InsufficientSupport
    src=WORK/read(WORK/(initial+'.json'))['best']
    folder=WORK/name
    out=WORK/(selector+'.json')
    if out.exists() and read(out)['initial']==src.name:
        return
    skip=''
    try:
        view=selected()[0]
        if (key not in read(src/'params.json').get('optical_scene',{}).get('filament',{}) or
               not {'lip_upper','lip_lower','alar'}.issubset(view.get('ann',{}))):
            raise Weak('No registered facial hair system')
        prepare(src,folder,view)
    except (Weak,InsufficientSupport) as error:
        skip=str(error)
        if folder.exists():
            dest=WORK/'rejected'/folder.name
            dest.mkdir(parents=True,exist_ok=True)
            i=0
            while (dest/str(i)).exists():
                i+=1
            folder.rename(dest/str(i))
    return search(initial,selector,name,proposal,criterion,'front face eye bare_face left45 right45',reason=skip)


def main():
    run('profile_transport','whisker_balance','p180_whisker','beard')


if __name__=='__main__':
    main()
