"""Optimise a smooth trim from measured, nonlinear per-angle Cycles responses."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import bevel_curve,wire_profile,wire_finish

OPT=read(ROOT/'configs/curve-fit.json')


def closed(data,links):
    """Exact shortest path with an explicit cost for joining the final edge to the first."""
    n,d=data.shape
    if (n<3 or d<2 or links.shape!=(d,d) or not np.isfinite(links).all() or not np.isfinite(data).all()):
        raise ValueError('Invalid labelled arc data')
    dist=np.full((d,d),np.inf)
    np.fill_diagonal(dist,data[0])
    prev=[]
    for local in data[1:]:
        alt=dist[:,:,None]+links
        prev.append(np.argmin(alt,axis=1))
        dist=local+np.min(alt,axis=1)
    start,last=np.unravel_index(np.argmin(dist+links.T),(d,d))
    path=[last]
    for step in reversed(prev):
        path.append(step[start,path[-1]])
    if path[-1]!=start:
        raise ValueError('Cyclic optimum did not close')
    return np.array(path[::-1],int)


def optimize(loss,trust,held,steps,smoothness,prior,radius,opt=OPT):
    from scipy.ndimage import gaussian_filter1d
    if (loss.shape!=(len(trust),len(steps)) or held.shape!=trust.shape or steps.ndim!=2
         or steps.shape[1]!=3 or not np.array_equal(steps[0],np.zeros(3)) or
         held.dtype!=bool or trust[~held].sum()<opt['confidence']*len(held) or
         not np.isfinite(steps).all() or min(smoothness,prior,radius)<=0):
        raise ValueError('Insufficient independent trim measurements')
    unit=steps/np.array(opt['scale'])
    # The angle penalty is independent of the illumination at that section.
    # No measured response or confidence from a reserved sector enters the fit.
    delta=unit[:,None]-unit[None,:]
    tv=np.linalg.norm(delta,axis=-1)*smoothness
    cost=np.zeros_like(loss,dtype=float)
    cost[~held]=loss[~held]*trust[~held,None]
    ids=closed(cost+prior*np.sum(unit**2,1),tv)
    return gaussian_filter1d(steps[ids],radius,axis=0,mode='wrap')


def cost(truth,signal):
    image=wire_profile.describe(signal)
    d=np.abs(np.linspace(-10.,10.,81))
    residual=abs(truth['samples']-signal)
    return (.83*residual[:,d<2.14].mean(1)+1.12*residual[:,(d>=2.14)&(d<5.48)].mean(1)
            +.28*abs(truth['roll']-image['roll'])+.047*abs(truth['center']-image['center'])
            +.023*abs(truth['width']-image['width']))


def proposals(parent,base,view,opt=OPT):
    from .optical_series import check
    schedule=read(base/'plan.json')
    series=read(base/'series.json')
    if (schedule['model']!=digest(parent/'portrait.blend') or not check(base,series) or
            series[0]['geometry']!=series[-1]['geometry']):
        raise ValueError('Missing radiometric measurements or repeat')
    steps=np.array([r['geometry']['settings'] for r in series[:-1]])
    samples,target,trust,held,_=wire_profile.reader(parent,view)
    signals=np.stack([samples(base/f'{i:03d}.png') for i in range(len(steps))])
    losses=[np.stack([cost(t,f) for f in signals[:,i]],axis=1) for i,t in enumerate(target)]
    original=np.zeros((2,len(held[0]),3))
    trials=[dict(field=original,method='retained')]
    for reg in opt['regularity']:
        field=np.array([optimize(v,w,h,steps,*reg,opt)
                      for v,w,h in zip(losses,trust,held,strict=True)])
        for coefficient in opt['strength']:
            profile=field*coefficient
            if (np.any(np.max(abs(profile-np.roll(profile,1,axis=1)),axis=(0,1))>opt['max_step'])
                    or np.any(np.max(abs(profile),axis=(0,1))>[.425,.335,.105])):
                continue
            if all(np.max(abs(t['field']-profile))>.001 for t in trials):
                trials.append(dict(field=profile,method='cyclic',regularizer=reg,strength=coefficient))
    return trials


def survey(parent,root,view,opt=OPT):
    lab=root/'section-tests'
    trials=proposals(parent,root/'curve-1',view,opt)
    sets=[row['field'].tolist() for row in trials]
    rows=bevel_curve.expose(parent,lab,view,sets,opt['seed'],opt['samples'])
    test=wire_profile.reader(parent,view)[-1]
    data=[test(lab/f'{i:03d}.png') for i in range(len(rows))]
    # Select only on fitted angles. Check the reserved arcs once.
    viable=[i for i,row in enumerate(data[1:],1) if wire_finish.passes(data[0]['fit'],row['fit'])]
    index=min(viable,key=lambda i:data[i]['fit']['score'],default=None)
    accepted=index is not None and wire_finish.confirmed(data[0],data[index])
    summary=dict(comparisons=data,fit_winner=index,eligible=accepted,trials=trials,
      request=digest(lab/'plan.json'),sensor=digest(lab/'series.json'),
      base=digest(root/'curve-1/series.json'),options=opt)
    write(lab/'measurements.json',summary)
    print('Selected on fitted arcs',index,'check',accepted,np.round(np.array(
       [[r[g]['score'] for g in ('fit','held')] for r in data]),6),flush=True)
    return summary


def proof(parent,root,view,result,opt=OPT):
    idx=result['fit_winner']
    if idx is None or not result['eligible']:
        return None
    options=[result['trials'][i]['field'].tolist() for i in (0,idx)]
    spec=opt['proof']
    test=wire_profile.reader(parent,view)[-1]
    tests=[]
    trial=read(root/'section-tests/series.json')[idx]['geometry']
    for label,seed,number,height in [('native',spec['seed'],spec['samples'],None),
            ('print',spec['oversample_seed'],spec['oversample_samples'],spec['height'])]:
        lab=root/'independent'/label
        samples=bevel_curve.expose(parent,lab,view,options,seed,number,height)
        if trial!=samples[1]['geometry']:
            raise ValueError('Different section reached proof stage')
        pair=[test(lab/f'{i:03d}.png') for i in range(2)]
        ok=wire_finish.confirmed(*pair)
        tests.append(dict(label=label,metrics=pair,series=digest(lab/'series.json'),ok=ok))
        print('Independent check',label,ok,[round(r['held']['score'],6) for r in pair],flush=True)
    paired=dict(passed=all(t['ok'] for t in tests),tests=tests,expected=trial,
                fit=digest(root/'section-tests/measurements.json'))
    write(root/'independent/results.json',paired)
    return paired


if __name__=='__main__':
    from .assembly import current
    from .analyze_photos import selected
    parent=current()
    root=CP/'rehearsal/lens-stock'/parent.name
    view=selected()[0]
    result=survey(parent,root,view)
    proof(parent,root,view,result)
