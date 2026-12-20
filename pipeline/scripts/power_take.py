"""Check new fixture intensities in the original camera against reserved and full-image measurements."""
from . import calibrated_power as cp,incident_light as il
from .common import CP,ROOT,OUT,read,write,digest
from .journal import signature
import numpy as np
import cv2 as cv

OPT=read(ROOT/'configs/power-take.json')
PAGE=cp.PAGE


def evaluate(a,b):
    if (set(a)!=set(b) or not np.isfinite([*a.values(),*b.values()]).all()
        or not set(OPT['guard']).issubset(a)):
        raise ValueError('Incomplete measurements')
    diff={k:(b[k]-a[k])*(-1. if k=='identity' else 1.) for k in a}
    limits={k:bool(diff[k]<=v) for k,v in OPT['guard'].items()}
    score=float(sum(diff[k]*v for k,v in OPT['weight'].items()))
    return dict(diff=diff,checks=limits,score=score,approved=bool(all(limits.values()) and score< -OPT['required']))


def protect(lamps,radiance):
    return bool(lamps and set(lamps)==set(radiance) and all(k.startswith('Recovered • ') and
           np.nextafter(cp.OPT['low'],-np.inf)<=v<=np.nextafter(cp.OPT['high'],np.inf) for k,v in radiance.items()))


def shot(power,key,stage,engine):
    from .runtime import blender
    base=read(PAGE/'pilot.json')
    group=ROOT/base['folder']
    fixtures=read(group/'fixtures.json')
    control=read(group/'spec.json')
    if (digest(group/'fixtures.json')!=base['model'] or digest(group/'spec.json')!=base['setup']
        or digest(OUT/'digital_human.blend')!=control['source']):
        raise ValueError('Lighting changed')
    expected={control['sources'][k]:v['energy'] for k,v in fixtures['lights'].items()}
    levels=power['parameters'][key]['lamps'] if key!='control' else dict.fromkeys(expected,1.)
    if not protect(expected,levels):
        raise ValueError('Unexpected lighting density')
    script=lambda name:digest(ROOT/'scripts'/(name+'.py'))
    recipe=dict(source=control['source'],worker=script('probe_power_take'),take=script('render'),
        meter=script('probe_ambient_portrait'),light=levels,fixtures=expected,settings=cp.OPT[stage],
        name=key,size=control['size'],response=control['response'],backend=engine,
        change=digest(PAGE/'power.json'),stage=stage)
    root=ROOT/power['root']/stage/(key+'-'+signature(None,recipe,[])[:12])
    def expose(folder):
        doc=folder/'recipe.json'
        if not doc.exists():
            write(doc,recipe)
        if read(doc)!=recipe:
            raise ValueError('Changed energy settings')
        proof=doc.with_name('exposure.json')
        if not proof.exists():
            blender('Light power '+key,'probe_power_take',doc,file=OUT/'digital_human.blend',log=folder/'cycles.log')
        result=read(proof)
        if (not result['reopened'] or digest(doc)!=result['source'] or digest(folder/'portrait.blend')!=result['model']
           or result['seed']!=recipe['settings']['seed'] or digest(folder/'matched.png')!=result['image']
           or digest(folder/'matched.json')!=result['meta']):
            raise ValueError('Changed fixture render')
    return il.clear_exposure(root,expose)


def measure(path,metrics,frame):
    from .evaluate import sample_regions
    img=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if img.dtype!=np.uint16:
        raise ValueError('Expected RGB16')
    masks=sample_regions(frame)
    orig=frame['rgb']/255.
    rgb=cv.resize(img,orig.shape[1::-1],interpolation=cv.INTER_AREA)[:,:,::-1]/65535.
    clip=lambda a,key:float((a[masks[key]>.5].max(axis=1)>OPT['clip']).mean())
    row=read(metrics)
    brightness={k:dict(source=clip(orig,k),render=clip(rgb,k)) for k in ('skin','forehead','nose')}
    err={k:row['regions'][k]['delta_e76'] for k in ('nose','skin','forehead','periocular','eyes')}
    err.update({'clip_'+k:abs(q['source']-q['render']) for k,q in brightness.items()})
    return err,brightness


def review(stage,labels):
    from . import production_batches as backend
    from .analyze_photos import selected
    cv.setNumThreads(3)
    frame=selected()[0]
    root,_,_=il.design()
    power=read(PAGE/'power.json')
    spec=power['request']
    if (frame['row']['sha256']!=spec['photo'] or spec['settings']!=cp.OPT or spec['worker']!=digest(cp.__file__)
        or digest(ROOT/power['root']/'observations.npz')!=power['observed']
        or [digest(PAGE/(k+'.json')) for k in ('pilot','replay')]!=spec['headers']):
        raise ValueError('Uncalibrated starting point')
    results={}
    engines=set()
    for k in ['control',*labels]:
        folder=shot(power,k,stage,backend.preferred())
        source=il.inspect(folder,root)
        exposure=read(folder/'exposure.json')
        engines.add(exposure['device'])
        if len(engines)>1:
            with backend.on('CPU'):
                return review(stage,labels)
        values,high=measure(folder/'matched.png',folder/'metrics.json',frame)
        values.update({i:source['observed'][i] for i in ['identity','mp','loss','fit','held']})
        test=evaluate(results['control']['values'],values) if k!='control' else None
        row=dict(values=values,clip=high,capture=source,passage=test,device=exposure['device'],
            model=exposure['model'],file=folder.relative_to(ROOT))
        results[k]=row
        write(folder/'ratio.json',row)
        if test:
            print('Energy',stage,k,round(test['score'],5),test['approved'],
                  [i for i,v in test['checks'].items() if not v],flush=True)
    order=sorted([k for k in labels if results[k]['passage']['approved']],
            key=lambda key:results[key]['passage']['score'])
    save=dict(input=digest(PAGE/'power.json'),gate=OPT,results=results,qualified=order)
    write(PAGE/(stage+'.json'),save)
    return save


def study():
    initial=review('first',list(cp.OPT['profiles']))
    finalists=initial['qualified'][:cp.OPT['maximum_held']]
    end=dict(first=digest(PAGE/'first.json'),winner=None,second=None)
    if finalists:
        final=review('second',finalists)
        end.update(second=digest(PAGE/'second.json'),winner=next(iter(final['qualified']),None))
    print('Fixture change',end['winner'],flush=True)
    write(PAGE/'decision.json',end)
    return end


if __name__=='__main__':
    study()
