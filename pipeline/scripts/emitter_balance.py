"""Calibrate individual physical reflection sources by their measured linear Cycles contributions."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import relay
from .transport import LUMA
from .irradiance import display,pseudo_huber
from .incident_layers import relight,pixels,accounting
WORK=CP/'feedback'
OPT=read(ROOT/'configs/emitter-balance.json')


def discrete(cfg):
    return any('relay' in history for history in cfg.get('inherited',[])+[cfg.get('native',{})])


def movements(src,lab,view,opt=OPT):
    import shutil
    settings=read(src/'params.json')
    p=lab/'transport'
    cache=WORK/'p185_relay'/'fit'/src.name
    if (not (p/'rays').exists() and (cache/'rays/paths.json').exists()
            and (cache/'alignment.json').exists() and read(cache/'alignment.json')['model']==digest(src/'portrait.blend')):
        p.mkdir(exist_ok=True,parents=True)
        shutil.copytree(cache/'rays',p/'rays')
        shutil.copyfile(cache/'alignment.json',p/'alignment.json')
    steps=relay.basis(src,p,view)
    lamps=read(p/'rays/lamps.json')
    groups={f'Panel{i:02d}':key for i,key in enumerate(sorted(lamps))}
    groups.update(Room='WORLD',Fixed=None)
    if discrete(settings):
        return False,[dict(params=[0,0.,0.,0.])],groups
    turns=settings['optical_scene']['hdri']['rotation']
    return True,[relay.rearrange(steps,k,amounts,turns) for k,*amounts in opt['proposals']],groups


def measure(src,path,view,motion,trial,groups,opt=OPT):
    from .runtime import blender
    from .waterline import border
    from .lash_arc import context
    region=context(view)
    wh=region['resolution']
    # Center each requested border between pixel edges for consistent truncation in Cycles.
    box=region['box']
    limits=border(box,wh)
    bound=[v+.14/wh[axis] for v,axis in zip(limits,[0,0,1,1],strict=True)]
    spec=dict(source=digest(src/'portrait.blend'),geometry=relay.frame.plan(src,view)['geometry'],trial=trial,
          motion=motion,seed=opt['seed'],samples=opt['samples'],sources=groups,box=box,border=bound,size=wh)
    doc=path/'spec.json'
    if not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Recovered source placement differs')
    proof=path/'groups.json'
    if not proof.is_file():
        blender('Panel sensitivity','probe_emitter_balance','measure',path,file=src/'portrait.blend',log=path/'cycles.log')
    data=read(proof)
    if (data['spec']!=digest(doc) or list(data['channels'])!=['Combined',*groups] or
       any(digest(path/(k+'.exr'))!=v for k,v in data['channels'].items())):
        raise ValueError('Changed source calibration')
    full=pixels(path/'Combined.exr')
    if full.shape!=(box[3]-box[1],box[2]-box[0],3):
        raise ValueError('Inconsistent camera border '+str((full.shape,box)))
    diagnostic=accounting(full,[pixels(path/(key+'.exr')) for key in groups],opt['required_sum_tolerance'])
    print('Reflected channels',trial['params'],data['device'],full.shape,diagnostic['relative_mae'],
          'powers',np.round(np.asarray(diagnostic['power']).mean(1)*1.e6,3),flush=True)
    write(path/'audit.json',diagnostic)
    return diagnostic


def capture(src,lab,view,opt=OPT):
    motion,trials,groups=movements(src,lab,view,opt)
    return [measure(src,lab/f'linear_{i:02d}',view,motion,spec,groups,opt) for i,spec in enumerate(trials)]


def matrix():
    y=LUMA.astype('d')
    y=y/y.sum()
    return np.vstack([np.ones(3),np.eye(3)-y[:,None]])


def spectrum(params,opt=OPT):
    a=np.asarray(params,dtype='d')
    result=a@matrix()+1.
    if (a.ndim!=2 or a.shape[-1]!=4 or not np.isfinite(result).all() or
             result.min()<opt['min_energy_factor'] or result.max()>opt['max_energy_factor']):
        raise ValueError('Nonphysical reflected intensity')
    return result


def recipe(names,params,amount,opt=OPT):
    if len(names)!=len(set(names)) or len(params)!=len(names) or not 0.<=amount<=1.:
        raise ValueError('Unidentified light source')
    return dict(zip(names,spectrum(params*amount,opt).tolist(),strict=True))


def fit(target,radiance,field,weight,gamma,exposure,regularization,opt=OPT):
    from scipy.optimize import minimize
    active=weight>0
    if active.sum()<140 or regularization<=0:
        raise ValueError('Insufficient measured rays')
    n=field.shape[-1]
    w=np.asarray(weight[active],dtype='d')
    w=(w/w.sum())[:,None]
    truth=target[active].astype('d')
    original=radiance[active].astype('d')
    response=field[active].astype('d')
    scale=opt['loss_scale']
    penalty=np.array([1.]+[opt['hue_prior']]*3)*regularization
    # Each Cycles source has a measured RGB response and three bounded
    # chromatic directions with zero luminance, plus one intensity coordinate.
    M=matrix()
    def evaluate(flat):
        x=flat.reshape(n,4)
        spectral=x@M
        incident=original+np.einsum('nck,kc->nc',response,spectral)
        result,derivative=display(incident,gamma,exposure)
        difference=result-truth
        cost,pull=pseudo_huber(difference,w,scale)
        grad=np.einsum('nc,nck->kc',pull*derivative,response)@M.T
        size=np.sum(penalty*x**2)
        return cost+size,(grad+2.*penalty*x).ravel()
    start=np.zeros(n*4)
    bounds=[tuple(opt['flux'])]+[(-opt['chroma'],opt['chroma'])]*3
    res=minimize(evaluate,start,jac=True,method='L-BFGS-B',bounds=bounds*n,
                 options=dict(maxiter=opt['max_iterations'],gtol=1.e-11,ftol=2.e-14,maxls=50))
    x=res.x.reshape(n,4)
    spectrum(x,opt)
    return x,dict(initial=evaluate(start)[0],fitted=res.fun,steps=res.nit,outcome=res.message,converged=res.success)


def optical_weights(view,box):
    from .evaluate import sample_regions
    from .ocular_strips import region,reserve
    a,b,c,d=box
    yy,xx=np.mgrid[b:d,a:c]
    focus=region(view)
    spec=sample_regions(view)
    i,j,k,l=focus['box']
    if not (a<=i<k<=c and b<=j<l<=d):
        raise ValueError('Incomplete lamp study')
    mask=spec['eyes'][b:d,a:c].astype('d')*.44+spec['periocular'][b:d,a:c]*.096
    mask[j-b:l-b,i-a:k-a]+=np.sum(focus['fields'],axis=0)*1.46
    mask*=~spec['glasses'][b:d,a:c].astype(bool)
    train,held=reserve(xx,yy,focus['px'])
    return view['rgb'][b:d,a:c].astype('d')/255.,mask*train,mask*held


def summarize(target,image,w):
    raw=np.average(abs(image-target).mean(-1),weights=w)
    coeff=(image-target)@LUMA
    diff=np.average(abs(coeff),weights=w)
    hue=np.average(abs(image-target-coeff[...,None]).mean(-1),weights=w)
    return dict(rgb=raw,luminance=diff,hue=hue,mae=.5*raw+.32*diff+.18*hue)


def solve(path,view,opt=OPT):
    from scipy.ndimage import gaussian_filter
    proof=read(path/'groups.json')
    spec=read(path/'spec.json')
    if proof['view']!='Standard':
        raise ValueError('Different transfer curve in the fitted capture scene')
    truth,active,held=optical_weights(view,spec['box'])
    blur=lambda a:gaussian_filter(a,(opt['filter_px'],opt['filter_px'],0.))
    camera=(proof['gamma'],proof['exposure'])
    base=blur(pixels(path/'Combined.exr'))
    names={k:v for k,v in spec['sources'].items() if k.startswith('Panel')}
    field=np.stack([blur(pixels(path/(key+'.exr'))) for key in names],axis=-1)
    rows=[]
    identity=np.zeros((len(names),4))
    for prior in [None]+opt['regularization']:
        value,record=(identity,{}) if prior is None else fit(truth,base,field,active,*camera,prior,opt)
        for fraction in ([0.] if prior is None else opt['steps']):
            gains=recipe(list(names.values()),value,fraction,opt)
            render=display(relight(base,field,np.asarray(list(gains.values()))),*camera)[0]
            fit_error=summarize(truth,render,active)
            reserved=summarize(truth,render,held)
            rows.append(dict(fit=fit_error,held=reserved,optimization=record,regularization=prior,fraction=fraction,
                             trial=dict(spec['trial'],power=gains)))
    print('Lamp model',spec['trial']['params'],np.round([[r[k]['mae'] for k in ('fit','held')] for r in rows],6),
          flush=True)
    write(path/'result.json',dict(proof=digest(path/'groups.json'),rows=rows))
    return read(path/'result.json')['rows']


def estimate(src,lab,view,opt=OPT):
    samples=capture(src,lab,view,opt)
    observations=[solve(lab/f'linear_{i:02d}',view,opt) for i in range(len(samples))]
    motion,trials,groups=movements(src,lab,view,opt)
    if motion:
        steps=relay.basis(src,lab/'transport',view)
        current=relay.rearrange(steps,0,[0.,0.,0.],read(src/'params.json')['optical_scene']['hdri']['rotation'])
    else:
        current=trials[0]
    current['power']=observations[0][0]['trial']['power']
    tests=[current]
    for i,r in enumerate(observations):
        if motion:
            tests.append(r[0]['trial'])
        for prior in opt['regularization']:
            subset=[x for x in r if x['regularization']==prior]
            best=min(subset,key=lambda x:x['fit']['mae'])
            if best['fit']['mae']<r[0]['fit']['mae']:
                tests.append(best['trial'])
    if len(tests)<=1+int(motion)*len(observations):
        raise relay.frame.Indeterminate('No measured optical energy improvement')
    rec=dict(origin=src.name,model=digest(src/'portrait.blend'),motion=motion,settings=opt,trials=tests)
    write(lab/'choices.json',rec)
    return rec


def exposure(src,lab,view,record,trials,seed,samples):
    return relay.expose(src,lab,view,trials,seed,samples,
            controller='probe_emitter_balance',metadata=dict(motion=record['motion']))


def screen(src,lab,view,opt=OPT):
    path=lab/'choices.json'
    if not path.exists():
        estimate(src,lab,view,opt)
    record=read(path)
    if record['settings']!=opt or record['model']!=digest(src/'portrait.blend'):
        raise ValueError('Exposure prior changed')
    return exposure(src,lab/'tests',view,record,record['trials'],opt['seed']+1,opt['screen_samples'])


GUARD=read(ROOT/'configs/emitter-guard.json')


def sensitivity(control,b,guard=GUARD):
    return sum(weight*b[k]/max(control[k],1.e-7) for k,weight in guard['contribution'].items())


def approve(a,control,b,motion,guard=GUARD):
    # A better cast shadow alone cannot justify a spectrum change.
    if motion and not relay.approved(a,b):
        return False
    if not motion and any(v>guard['wider']*a['band'][k] for k,v in b['band'].items()):
        return False
    return (all(b[k]<control[k]*factor for k,factor in guard['relative'].items())
           and sensitivity(control,b,guard)<1.-guard['required'])


def passed(a,control,b,motion):
    return all(approve(a[k],control[k],b[k],motion) for k in ('fit','held'))


def select(results,baseline,motion):
    valid=[i for i,(v,ctrl) in enumerate(zip(results,baseline,strict=True)) if i!=ctrl and
            approve(results[0]['fit'],results[ctrl]['fit'],v['fit'],motion)]
    def cost(i):
        a,b=results[0]['fit'],results[i]['fit']
        return .44*sensitivity(a,b)+.56*relay.relative(a,b)
    return min([0]+valid,key=cost)


def references(rec):
    base={}
    rows=[]
    for i,trial in enumerate(rec['trials']):
        key=tuple(trial['params'])
        if all(v==[1.,1.,1.] for v in trial['power'].values()):
            base[key]=i
        if key not in base:
            raise ValueError('Missing zero-power-change calibration')
        rows.append(base[key])
    return rows


def study(src,lab,view,opt=OPT):
    path=screen(src,lab,view,opt)
    record=read(lab/'choices.json')
    ctx=relay.context(src,lab,view)
    results=relay.readout(ctx,path)
    bases=references(record)
    j=select(results,bases,record['motion'])
    index=bases[j]
    trial=record['trials'][j]
    rec=dict(index=j,control=index,rows=results,series=digest(path/'series.json'),verified=False,
           trial=trial,motion=record['motion'],guard=GUARD,transfer=digest(lab/'choices.json'))
    if j and passed(results[0],results[index],results[j],record['motion']):
        order=[0,index,j] if index else [0,j]
        proof=exposure(src,lab/'confirm',view,record,[record['trials'][i] for i in order],
                                  opt['seed']+2,opt['confirm_samples'])
        values=relay.readout(ctx,proof)
        good=passed(values[0],values[-2],values[-1],record['motion'])
        rec.update(verified=good,confirmation=values,repeat=digest(proof/'series.json'))
    write(lab/'decision.json',rec)
    return rec


def proposal(parent,folder,cfg,view):
    """Fit power and spectrum per real rectangular source, including a fixed-energy control at the same frame pose. Require independent iris, colour and shadow measurements, then the complete portrait."""
    from . import pantoscopic
    if (not view.get('ann',{}).get('nose_cast_edges') or not view.get('ann',{}).get('eyelids') or
           not cfg.get('optical_scene',{}).get('detailed',{}).get('window') or
           not cfg.get('optical_scene',{}).get('hdri') or not (parent/'optics.npz').is_file()):
        raise relay.frame.Indeterminate('Missing frame or reflected lamp measurements')
    if any('standoff' in h for h in cfg.get('inherited',[])):
        raise relay.frame.Indeterminate('The separate frame fit already changed this aperture')
    lab=folder/'fit'/parent.name
    result=study(parent,lab,view)
    if not result['verified']:
        raise relay.frame.Indeterminate('Energy transfer failed to reproduce on both protected iris regions')
    t=result['trial']
    g=relay.frame.plan(parent,view)['geometry']
    if result['motion']:
        with np.load(parent/'optics.npz') as raw:
            changes=pantoscopic.geometry(dict(raw),np.asarray(g['eye']),t['step'],g['depth'])
        tmp=folder/'corrected.partial.npz'
        np.savez(tmp,**changes)
        tmp.replace(folder/'optics.npz')
        cfg['optical_scene']['hdri']['rotation']=t['room']
    cfg['native']=dict(emitter_balance=dict(geometry=g,guides=digest(folder/'optics.npz'),trial=t,
                      motion=result['motion']))
    return dict(placement=result['motion'],parameters=t['params'],controls=result['control'],
                n=len(t['power']),gain=np.percentile(list(t['power'].values()),[0,10,50,90,100]),
                verification=digest(lab/'decision.json'),note='Reflector spectra are inferred from the single photograph.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .feedback import load_rgb
    if read(folder/'changes.json')['updates']['placement']:
        return relay.criterion(parent,folder,before,after)
    ctx=relay.context(parent,folder/'fit'/parent.name,selected()[0])
    a,b=[relay.score(ctx,load_rgb(p/'matched.png')) for p in (parent,folder)]
    detail=consistency(parent,folder,before,after,['eyes','glasses','skin','head'])
    gate=relay.frame.OPT['gate']
    ok=(passed(a,a,b,False) and detail['dino'][1]<detail['dino'][0]*gate['dino'] and
             detail['regional'][1,0]<detail['regional'][0,0]*GUARD['eye_gate'] and
             detail['aligned'][1]>detail['aligned'][0]-gate['aligned'] and
             detail['delta_e'][1,0]<detail['delta_e'][0,0]+gate['eyes'])
    return bool(ok),dict(original=a,candidate=b,**detail)


def main():
    from .native_pass import perform
    return perform('relay','emitter_balance','p186_relamp',proposal,criterion,
                   'front face eye bare_eye bare_face left45 right45 left90 right90',relay.frame.Indeterminate)


if __name__=='__main__':
    main()
