"""Fit the visible sweep and reflected colour along the temple rods, with fixed end stops."""
import numpy as np
from .common import CP,ROOT,read,digest,write
from .endpiece import smooth

OPT=read(ROOT/'configs/arm-profile.json')


def shape(stock,side,params,opt=OPT):
    lo,hi=np.array(opt['bounds']).T
    p=np.asarray(params,float)
    if (stock.shape!=(90,14,3) or side not in ('R','L') or p.shape!=(6,)
         or not np.isfinite(p).all() or (p<lo).any() or (p>hi).any()):
        raise ValueError('Invalid temple guides or displacement')
    outer,drop,inner,lift,taper,_=p
    i=np.arange(len(stock),dtype=float)
    def support(start,peak,plateau,end):
        return smooth((i-start)/(peak-start))*(1.-smooth((i-plateau)/(end-plateau)))
    w=support(4.,19.,68.,84.)
    if side=='L':
        x=-inner*support(4.,23.,38.,77.)
        y=lift*support(10.,39.,59.,85.)
        y[84:]=0.
    else:
        x=-outer*support(4.,24.,30.,54.)
        y=-drop*support(8.,34.,60.,83.)
    motion=np.stack([x,y,np.zeros(len(x))],axis=1)
    # Roll both cross sections more narrowly away from the solder
    # joints while preserving the measured front and sleeve insertions.
    section=stock-stock.mean(1)[:,None]
    v=stock+motion[:,None]-taper*w[:,None,None]*section*np.array([1.,.655,1.])
    if np.max(np.linalg.norm(np.diff(v.mean(1),n=2,axis=0),axis=1))>opt['max_bend']:
        raise ValueError('Excessive local bend')
    return v


def candidates(opt=OPT):
    from scipy.stats import qmc
    lo,hi=np.array(opt['bounds']).T
    field=qmc.Sobol(len(lo),scramble=True,seed=opt['seed']).random_base2(opt['power'])
    return opt['pilot']+np.round(lo+field*(hi-lo),5).tolist()


def masks(h,w,opt=OPT):
    _,x=np.indices((h,w))
    test=(x+opt['offset'])%opt['period']<opt['separate']
    return ~test,test


def errors(ref,observed,opt=OPT):
    if (ref.shape!=observed.shape or ref.ndim!=3 or ref.shape[-1]!=3
          or not np.isfinite(observed).all() or min(ref.shape[:2])<8):
        raise ValueError('Missing temple pixels')
    d=ref.astype('d')-observed
    rgb=abs(d).mean(2)
    chroma=abs(d-d.mean(2,keepdims=True)).mean(2)
    # Vertical slope only. Columns reserved for testing never enter the fit.
    edge=np.abs(np.gradient(d.mean(2),axis=0))
    cost=.73*rgb+.17*chroma+.10*edge
    fit,held=masks(*ref.shape[:2],opt)
    return dict(fit=float(cost[fit].mean()),held=float(cost[held].mean()),all=float(cost.mean()))


def score(row,area):
    if len(row['arm'])!=2:
        raise ValueError('Two complete external supports required')
    return sum(item[area] for item in row['arm'])/2.


def winner(rows):
    # zero is the source. one is the established roll profile without adaptation.
    return min(range(1,len(rows)),key=lambda n:score(rows[n],'fit'))


def improved(old,new,opt=OPT):
    fit,held,each=opt['pair_gain']
    return bool(score(new,'fit')<score(old,'fit')*(1.-fit)
          and score(new,'held')<score(old,'held')*(1.-held)
          and all(q['all']<p['all']*(1.-each) and q['held']<p['held']
                  for p,q in zip(old['arm'],new['arm'],strict=True)))

class Inapplicable(ValueError):
    pass


def initial(parent):
    from . import endpiece
    work=parent.parent
    previous=work/'p235_stock'
    doc=previous/'bench/decision.json'
    if not doc.exists() or not (previous/'hardware/distances.json').exists():
        raise Inapplicable('No supported endpiece experiment')
    info=read(doc)
    if not info['qualified'] or info['source']!=digest(parent/'portrait.blend'):
        raise Inapplicable('Only transfer from a locally qualified alternative on this same source')
    if (not endpiece.mechanical(previous)[0] or read(previous/'prepared.json')['statistics']!=info['geometry']
         or digest(doc)!=read(previous/'params.json')['native']['endpiece']['decision']):
        raise ValueError('Physical witness is missing')
    return dict(from_stock=info['control'],geometry=info['geometry'],provenance=digest(doc))


def safe_trials(parent,opt=OPT,additional=None):
    """Evaluate mid-sections, not just centreline points, against the actual high mesh."""
    from .surface_contact import Surface
    from .ear_hook import clearance
    cfg=read(parent/'params.json')
    skin=Surface.surface(CP/cfg['material']['bake_dir'])
    witness=parent.parent/'p235_stock/hardware/evaluated.npz'
    with np.load(witness) as data:
        arms={s:data['Temple.'+s].reshape(90,14,3) for s in 'RL'}
    chosen=[dict(params=[]),dict(params=['stock'])]
    safety=[]
    for params in candidates(opt) if additional is None else additional:
        gap={}
        for s in 'RL':
            rod=shape(arms[s],s,params,opt)
            d=clearance(skin,rod)[0]
            gap[s]=float(d.min())
        passed=min(gap.values())>opt['minimum_clearance']
        if passed:
            chosen.append(dict(params=params))
        safety.append(dict(params=params,minimum_mm=gap,admitted=passed))
    if len(chosen)<3:
        raise Inapplicable('No clear projection of both temples')
    return chosen,safety


def measurements(view,path,opt=OPT):
    from . import endpiece
    from .feedback import load_rgb
    frame=load_rgb(path,view['rgb'].shape[1::-1])
    photo=view['rgb'].astype('d')/255.
    values=[]
    for x,y,u,v in opt['support']:
        region=frame[y:v,x:u]
        if not region.size or region.mean()<.061:
            raise ValueError('Incomplete arm exposure')
        values.append(errors(photo[y:v,x:u],region,opt))
    return dict(arm=values,**endpiece.readouts(view,path))


def expose(src,lab,view,label,controls,stock,run=True,opt=OPT,refit=False):
    from . import endpiece
    from .runtime import blender
    from .production_batches import on
    from .optical_series import check
    from .pigment_delta import resized
    from .waterline import border
    worker='probe_satin' if refit else 'probe_arm_profile'
    edge,samples,seed=(SATIN if refit else opt)['batches'][label]
    base=list(view['rgb'].shape[1::-1])
    if view['row']['sha256']!=endpiece.OPT['source'] or base!=[1280,1707]:
        raise Inapplicable('No independent connection observations on this image')
    size=[round(x*edge/max(base)) for x in base]
    box=resized(endpiece.OPT['exposure_rect'],base,size)
    folder=lab/label
    model=src/'portrait.blend'
    plan=dict(model=digest(model),trials=controls,original=base,resolution=size,samples=samples,
              seed=seed,border=border(box,size),box=box,worker=digest(ROOT/'scripts'/(worker+'.py')),
              calibration=opt,**stock)
    if refit:
        plan.update(satin=SATIN,original_worker=digest(ROOT/'scripts/probe_arm_profile.py'))
    recipe=folder/'plan.json'
    if run and not recipe.exists():
        write(recipe,plan)
    if read(recipe)!=plan:
        raise ValueError('Different arm or lens conditions')
    if run and not (folder/'series.json').exists():
        with on('CPU'):
            blender('Support profile '+label,worker,'study',folder,
                    file=model,log=folder/'cycles.log')
    doc=read(folder/'series.json')
    if not check(folder,doc):
        raise ValueError('Changed probe processor')
    gamma=exposure=None
    rows=[]
    for i,(trial,image) in enumerate(zip(controls,doc,strict=True)):
        item=image['geometry']
        if item['settings']!=trial['params'] or image['device']!='CPU':
            raise ValueError('Unregistered shape')
        if i==0 and item['states'] or i==1 and item['states']!=stock['geometry']['states']:
            raise ValueError('Different control')
        if i>=2:
            if gamma is not None and (item['gamma']!=gamma or item['exposure']!=exposure):
                raise ValueError('Brightness changed')
            gamma,exposure=item['gamma'],item['exposure']
            if set(item['states'])!={'R','L'}:
                raise ValueError('Missing proof of contact')
            for side,row in item['states'].items():
                q=row['surfaces']
                if (q['Lens'] or min(q[k] for k in ['Earpiece','Hinge','Pivot pin'])<=0
                       or row['source']!=stock['geometry']['states'][side]['coordinates']['Temple']):
                    raise ValueError('Shaft separation or unintended contact')
        rows.append(measurements(view,folder/f'{i:03d}.png',opt))
    return rows,doc

def valid(triplet,opt=OPT):
    from . import endpiece
    if len(triplet)!=3:
        return False
    base,sweep,current=triplet
    return bool(endpiece.test_frames([base,current]) and improved(sweep,current,opt)
                and endpiece.avg(current['profiles'],'all')<=endpiece.avg(sweep['profiles'],'all')+opt['max_outer_change'])


def paired(exposures,opt=OPT):
    return set(exposures)=={'screen','repeat','print'} and all(valid(q,opt) for q in exposures.values())


def study(parent,lab,view,run=True,opt=OPT):
    base=initial(parent)
    survey,prior=safe_trials(parent,opt)
    samples,_=expose(parent,lab,view,'screen',survey,base,run,opt)
    candidates2=refine(survey,samples,opt)
    controls,safety=safe_trials(parent,opt,additional=[item['params'] for item in candidates2[2:]])
    screen,rows=expose(parent,lab,view,'refit',controls,base,run,opt,refit=True)
    n=winner(screen)
    if n<2:
        raise Inapplicable('Unaltered arm was closest to both exposed supports')
    initial_three=[controls[i] for i in (0,1,n)]
    measured=rows[n]['geometry']
    surveys={'screen':[screen[i] for i in (0,1,n)]}
    for k in ['repeat','print']:
        values,doc=expose(parent,lab,view,k,initial_three,base,run,opt,refit=True)
        if doc[2]['geometry']!=measured:
            raise ValueError('Inconsistent arm finish or shape')
        surveys[k]=values
    report=dict(source=digest(parent/'portrait.blend'),index=n,initial=base,options=len(controls),
         geometry=measured,control=controls[n],panels=surveys,qualified=paired(surveys,opt),screen=screen,
         first=dict(options=len(survey),winner=winner(samples),scores=samples,safety=prior),
         safety=safety,verified={k:digest(lab/k/'series.json') for k in ('screen','refit','repeat','print')})
    f=lab/'decision.json'
    if run and not f.exists():
        write(f,report)
    if read(f)!=report:
        raise ValueError('Different finish or changed exposure')
    return report


def record(doc):
    result=read(doc)
    return dict(edit=dict(decision=digest(doc),control=result['control']),source=result['initial']['provenance'],
         chosen=result['index'],count=result['options'],qualified=result['qualified'],
         provenance='Inferred geometry behind both endpieces, from a single view. Fixed pivots and acetate tips.')


def proposal(parent,folder,cfg,view):
    """Reapply only the tested optical profile, fit both temple rods behind it, recheck contact and use new exposures at the sensor and plate resolutions."""
    root=folder/'bench'
    doc=root/'decision.json'
    if root.parent.parent.name!='feedback':
        raise ValueError('Missing portrait history')
    study(parent,root,view,not doc.exists())
    data=record(doc)
    cfg['native']=dict(arm_profile=data['edit'])
    return data


def criterion(parent,folder,before,after):
    from . import endpiece
    from .analyze_photos import selected
    ok,info=endpiece.criterion(parent,folder,before,after)
    view=selected()[0]
    series=[measurements(view,p/'matched.png') for p in (parent,parent.parent/'p235_stock',folder)]
    same=valid(series)
    info.update(arm_recheck=series,arm_pass=same)
    return bool(ok and same),info


def audit(parent,folder):
    from .analyze_photos import selected
    from .endpiece import mechanical
    lab=folder/'bench'
    result=study(parent,lab,selected()[0],False)
    data=record(lab/'decision.json')
    if (read(folder/'prepared.json')['statistics']!=result['geometry']
          or read(folder/'changes.json')['updates']!=data or read(folder/'params.json')['native']['arm_profile']!=data['edit']):
        raise ValueError('Fitted rod differs from the measured script')
    documents=read(folder/'post/scores.json')['runs']
    if any(documents[q.name]['image_sha256']!=digest(q/'matched.png') for q in (parent,folder)):
        raise ValueError('Different registered portrait')
    for k in ('delta.npy','bindings.npz','optics.npz','albedo.png','pores.png','roughness.png',
              'subsurface.png','specular.png','illumination_mask.png'):
        if digest(folder/k)!=digest(parent/k):
            raise ValueError('Non-optical change to '+k)
    assembly=read(folder/'hardware/distances.json')
    if any('min_gap_mm' not in item for item in assembly['surfaces'].values()):
        raise ValueError('Partially measured assembly')
    return dict(selected=result['index'],total=result['options'],qualified=result['qualified'],
                assembly=mechanical(folder)[1])


def stage():
    from .native_selection import build
    return build('endpiece','arm_profile',236,'rod',
        'endpiece probe_endpiece probe_satin probe_relay optical_series postauricular probe_mount mount assembly '
        'appearance_metrics complexion pigment_delta wire_finish anchor surface_contact ear_hook',
        ['arm-profile','arm-satin','endpiece','wire-finish','mount','anchor','ear-hook'],criterion,audit)


SATIN=read(ROOT/'configs/arm-satin.json')


def finish(factor,opt=SATIN):
    """A common neutral satin coating. Only the two hidden arms share this material."""
    if not 0.<=factor<=1.:
        raise ValueError('Outside measured optical interval')
    f=float(factor)
    light=np.array(opt['bright'])
    dark=np.array(opt['dark'])
    return {'Base Color':(dark+f*(light-dark)).tolist(),'Roughness':.219+.12*f,
            'Coat Weight':.22-.13*f,'Coat Roughness':.105+.18*f,
            'Metallic':.43-.33*f,'Specular IOR Level':.53-.11*f}


def refine(controls,values,opt=OPT,coating=SATIN):
    from scipy.stats import qmc
    loc=winner(values)
    if loc<2:
        raise Inapplicable('No improved support to refine')
    best=np.array(controls[loc]['params'],float)
    raw=qmc.Sobol(6,scramble=True,seed=coating['seed']).random_base2(coating['power'])
    lo,hi=np.array(opt['bounds']).T
    values=lo+raw*(hi-lo)
    w=np.array(coating['towards'])
    values[:,:5]=lo[:5]+np.clip((best[:5]-lo[:5])+(raw[:,:5]-.5)*(hi-lo)[:5]*w,0.,(hi-lo)[:5])
    # Recheck the old optimum and each endpoint of the new material interval.
    values[:3,:5]=best[:5]
    values[:3,5]=np.array([.05,.51,.96])
    return controls[:2]+[dict(params=p) for p in values.round(5).tolist()]

def prepare(parent,folder):
    """The second exposure uses a different Blender worker from the initial profile."""
    from . import revision,native_pass,polish
    from .analyze_photos import selected
    from .runtime import blender
    file=folder/'changes.json'
    if not file.is_file():
        _,cfg=polish.candidate(parent,folder.name)
        cfg.setdefault('inherited',[]).append(cfg.pop('native'))
        data=proposal(parent,folder,cfg,selected()[0])
        write(folder/'params.json',cfg)
        write(file,dict(parent=parent.name,previous_loss=read(parent/'metrics.json')['loss'],
                        updates=data,rationale=proposal.__doc__))
    if not revision.reusable(folder,revision.request(parent,folder)):
        if (folder/'scene.json').exists():
            raise ValueError('Scientific evidence exists for a different arm solution')
        blender(folder.name+'-prepare','probe_satin','prepare',folder,
                file=parent/'portrait.blend',log=folder/'prepare.log')
    native_pass.confirm(parent,folder,'arm_profile')


def main():
    from . import revision,native_pass
    work=CP/'feedback'
    parent=work/read(work/'endpiece.json')['best']
    folder=work/'p236_rod'
    selection=work/'arm_profile.json'
    if selection.exists() and read(selection)['initial']==parent.name:
        return read(selection)
    skip=''
    try:
        prepare(parent,folder)
    except Inapplicable as exc:
        skip=str(exc)
        native_pass.archive(folder)
    return revision.search('endpiece','arm_profile',folder.name,proposal,criterion,
                           'front face left45 right45 left90 right90 eye',reason=skip)


if __name__=='__main__':
    main()
