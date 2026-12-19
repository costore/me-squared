"""Choose hair cross sections and pixel footprint using independently seeded path samples."""
import numpy as np
import cv2 as cv
from .common import read,ROOT,digest,write
from .regions import blur
from .runtime import blender
from .feedback import load_rgb

OPT=read(ROOT/'configs/sensor.json')


def validate(opt):
    if len(set(opt['seeds']))!=2 or len(opt['seeds'])!=2 or not len(opt['variants']):
        raise ValueError('Two independent seeds per filtration setting are required')
    for item in opt['variants']:
        if not .80<=item['width']<=2.2 or item['shape'] not in ('THICK','RIBBONS'):
            raise ValueError('Unsupported pixel filter or hair shape')
    if len(opt['frequency_px'])!=len(opt['frequency_gain'])+1:
        raise ValueError('Spatial frequency weights do not match the bands')


def measure(target,first,second,active):
    def center(value):
        region=value[active].astype('d')
        return region-region.mean()
    t,a,b=map(center,(target,first,second))
    return dict(target=np.sqrt(np.mean(t*t)),reproducible=np.sqrt(max(0.,np.mean(a*b))),
          noise=np.sqrt(np.mean((a-b)**2)*.5),error=np.sqrt(np.mean((.5*(a+b)-t)**2)),sites=len(t))


def penalty(data):
    ref=data['target']
    stable=data['reproducible']
    over=stable>ref
    distance=abs(np.log((stable+.0035)/(ref+.0035)))
    noise=data['noise']/(ref+.007)
    mismatch=data['error']/(ref+.007)
    return distance*(1.24 if over else 1.)+.47*noise+.26*mismatch


def assess(view,paths,opt):
    from .evaluate import sample_regions
    masks=sample_regions(view)
    h,w=view['rgb'].shape[:2]
    images=[view['rgb'].astype('f')/255.,*[load_rgb(p,(w,h)) for p in paths]]
    ranges=[blur(masks[k].astype('f'),1.8)>.83 for k in opt['zone_weight']]
    # The score separates cross-seed covariance from noise. Nearby high
    # contrast edges on glasses must not stand in for brow or eyelid hairs.
    parts={}
    for name,mask in zip(opt['zone_weight'],ranges):
        mask&=blur(masks['glasses'].astype('f'),2.38)<.045
        if name in ('skin','beard','hair'):
            mask&=blur(masks[name].astype('f'),3.6)>.87
        if mask.sum()>130:
            parts[name]=mask
    if not parts:
        raise ValueError('No valid facial samples for sensor fit')
    gray=[im@np.array([.26,.63,.11],'f') for im in images]
    result={key:[] for key in parts}
    now=gray
    score=0.
    for edge,weight in zip(opt['frequency_px'][1:],opt['frequency_gain']):
        low=[blur(im,edge) for im in gray]
        diff=[k-j for k,j in zip(now,low)]
        for zone,mask in parts.items():
            data=measure(*diff,mask)
            p=penalty(data)
            result[zone].append(dict(**data,cost=p))
            score+=weight*opt['zone_weight'][zone]*p
        now=low
    return dict(regions=result,cost=score)


def sweep(parent,folder,view,opt=OPT):
    import time
    start=time.monotonic()
    validate(opt)
    source=digest(parent/'portrait.blend')
    trials=[]
    for i,parameters in enumerate(opt['variants']):
        place=folder/'sensor'/('%02d'%i)
        place.mkdir(exist_ok=True,parents=True)
        signature=dict(parent=source,parameters=parameters,seeds=opt['seeds'],samples=opt['probe_samples'])
        config=place/'settings.json'
        if config.is_file() and read(config)!=signature:
            raise ValueError('Camera experiment belongs to a different control')
        write(config,signature)
        renders=[place/('seed_%d.png'%s) for s in opt['seeds']]
        if (not all(f.exists() for f in renders) or not (place/'complete.json').exists() or
                  not (place/'portrait.blend').exists()):
            if time.monotonic()-start>opt['budget_minutes']*60.:
                raise RuntimeError('Camera experiment time limit')
            blender('sensor%02d'%i,'probe_sensor',place,file=parent/'portrait.blend',log=place/'cycles.log')
        meta=read(place/'complete.json')
        for p in [*renders,place/'portrait.blend']:
            if meta['files'].get(p.name)!=digest(p):
                raise ValueError('Sensor file changed after recording '+p.name)
        data=assess(view,renders,opt)
        write(place/'metrics.json',data)
        # Prefer a slightly wider kernel if narrower alternatives are statistically tied.
        score=data['cost']+opt['damping']*max(0.,1.24-parameters['width'])
        row=dict(index=i,**parameters,loss=score,raw=data['cost'])
        write(place/'changes.json',dict(parent=parent.name,settings=signature,rationale=
              'Identical geometry, paired path seeds. Compare stable detail and incoherent noise at the source resolution.',result=row))
        trials.append(row)
        print('Camera',row,flush=True)
    result=dict(initial=trials[0],selected=min(trials,key=lambda a:a['loss']),candidates=trials)
    write(folder/'sensor/choice.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Calibrate the Cycles reconstruction filter and strand cross section using seed-independent microcontrast in the actual face."""
    decision=sweep(parent,folder,view)
    chosen=decision['selected']
    cfg['optical_scene']['sensor']={k:chosen[k] for k in ('shape','width')}
    cfg.update(quality=OPT['samples'],final_finish=True)
    return decision


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    data=read(folder/'sensor/choice.json')
    def score(root):
        return assess(view,[root/'matched.png']*2,OPT)['cost']
    a,b=map(score,[parent,folder])
    return (data['selected']['loss']<data['initial']['loss'] and b<a*1.015),dict(
        paired=[r['loss'] for r in data['candidates']],single_image_only=[a,b])
