"""Suppress isolated green sources without bleaching warm reflected light."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from . import ocular_lighting as oc,wet_reflections as wet
from .feedback import WORK,load_rgb
from .transport import LUMA

OPT=read(ROOT/'configs/reflection-colour.json')


def restrict(card,minimum):
    color=np.array(card['color'])
    if color[1]<=max(color[0],color[2]) or min(color)>=minimum*color[1]:
        return card
    result=np.maximum(color,minimum*color[1])
    energy=(color@LUMA)/(result@LUMA)
    return dict(card,color=result.tolist(),radiance=card['radiance']*energy)


def plan(steps,limits):
    frames=[None]
    for minimum in limits:
        for q in steps[1:]:
            lights=q['used']
            panels=[restrict(c,minimum) for c in lights['panels']]
            frames.append(dict(q,used=dict(lights,panels=panels)))
    return frames


def excess(img,weight):
    select=np.maximum(.0,img[...,1]-.5*(img[...,0]+img[...,2])-.016)
    return float(np.sqrt(np.average(select**2,weights=weight)))


def measure(v,path):
    region=wet.region(v)
    roi=region['box']
    source=region['goal']
    rings=region['cores']
    target=[excess(source,m) for m in rings]
    rgb=load_rgb(path,v['rgb'].shape[1::-1])[roi]
    result=[excess(rgb,m) for m in rings]
    return dict(reference=target,observed=result,peak_excess=max(np.array(result)-target))


def protected(scores,levels,opt=OPT):
    options=[0]+[i for i,r in enumerate(levels[1:],1) if r['peak_excess']<=opt['max_green_excess']]
    return options[oc.pick([scores[i] for i in options])]


def survey(parent,folder,view,opt=OPT):
    # Reuse the earlier aperture directions only if the frame, gaze and eye geometry
    # are identical. Any change of room lighting is evaluated on the new scene.
    base=WORK/read(wet.BASE/'source.json')['source']
    a,b=(read(z/'params.json') for z in (base,parent))
    same=(a['glasses']==b['glasses'] and a['eyes']==b['eyes'] and
          all(a['optical_scene'].get(k)==b['optical_scene'].get(k) for k in
                 ['axis_shift_rad','color_gain','cornea_roughness','iris_gain']) and
          all(digest(base/q)==digest(parent/q) for q in ('delta.npy','optics.npz')))
    reference=base if same else parent
    trial_settings=dict(oc.OPT,bracket=opt['trials'],minimum_white=.27,seed=opt['seed'],probe_samples=opt['probe_samples'])
    experiment=folder/'test.json'
    if not experiment.is_file():
        study=oc.study(reference,folder,view,trial_settings)
        study.update(steps=plan(study['steps'],opt['thresholds']),scene=digest(parent/'portrait.blend'),
             direction_source=reference.name,policy=opt)
        write(experiment,study)
    job=read(experiment)
    if job['policy']!=opt or job['direction_source']!=reference.name:
        raise ValueError('Coating study inputs changed')
    result=oc.screen(parent,folder,view,trial_settings)
    levels=[measure(view,folder/('%02d.png'%i)) for i in range(len(job['steps']))]
    winner=protected(result['scores'],levels,opt)
    record=dict(result,selected=winner,choice=job['steps'][winner],saturation=levels)
    write(folder/'protected.json',record)
    return record


def proposal(parent,folder,cfg,view):
    """Protect natural warm illuminants. Constrain only excess green in an individual glint at fixed light flux. Re-measure both iris patches, preserving different colour in each reflection."""
    result=survey(parent,folder,view)
    i=result['selected']
    if not i:
        raise wet.Unverified('Unconfirmed angular highlights or excess green bias')
    oc.carry(cfg,result['choice'])
    cfg['quality']=OPT['samples']
    return dict(probe=i,control=result['scores'][0],trial=result['scores'][i],settings=OPT,
                saturation=result['saturation'][i],reflection=result['choice'],
                receipt=digest(folder/'protected.json'))


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    ok,log=wet.criterion(parent,folder,before,after)
    v=selected()[0]
    old,new=[measure(v,p/'matched.png') for p in [parent,folder]]
    return bool(ok and new['peak_excess']<=OPT['max_green_excess']),dict(log,saturation=[old,new])


if __name__=='__main__':
    import sys
    from .surface_pass import search
    stage=read(WORK/'ocular_lighting.json')
    reason=''
    if stage['best']!=stage['initial']:
        reason='Prior calibrated reflection retained'
    elif not (wet.BASE/'capture.json').exists():
        reason='Missing irradiance bank'
    search(sys.modules[__name__],'shadow_constraints','reflection_colour','p137_spectrum',
           'front bare_eye eye left45 face',reason,errors=(wet.Unverified,))
