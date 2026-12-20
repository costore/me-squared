"""Refine the reflected highlight range from measured aperture statistics and tissue hue."""
import numpy as np
from .common import ROOT,read
from .glints import patches,summary,reflections,distance
from .regions import linear
from .feedback import WORK,load_rgb


def meter(ref,actual,gamma,options):
    def bands(data):
        result=[]
        for r in data:
            def signal(item):
                return linear((max(1.,r[item])/255.)**gamma)
            low=signal('p10')
            peak=(signal('p95')*.78+signal('peak')*.22-low)
            result.append([low,max(.001,peak),max(.001,r['texture'])])
        return np.maximum(np.array(result),1.e-6)
    scale=bands(ref)/bands(actual)
    amount=options['texture']
    high=np.mean(scale[:,1]**(1.-amount)*scale[:,2]**(1.24*amount))
    low=np.mean(scale[:,0]**1.28)
    return dict(peak=np.clip(high,*options['peak']),floor=np.clip(low,*options['floor']),
                 ratios=scale)


def tint(target,current):
    a=(np.asarray(target)+4.)/(np.asarray(current)+4.)
    return np.clip((a/max(.005,np.mean(a)))**.88,.64,1.42)


def proposal(parent,folder,cfg,view):
    """Correct dark-point, specular peaks and tissue colour independently using the retained measured light probes."""
    opt=read(ROOT/'configs/clear_eye.json')
    source=WORK/'p45_eyelight'
    known=read(source/'params.json')
    photo=view['rgb'].astype('f')/255.
    initial=load_rgb(source/'matched.png',photo.shape[1::-1])
    desired=reflections(photo,view)
    observed=reflections(initial,view)
    gain=meter(desired,observed,cfg['camera']['gamma'],opt)
    cfg.update(eyes=known['eyes'],optical_scene=known['optical_scene'],quality=opt['samples'])
    settings=cfg['optical_scene']
    hdri=settings['hdri']
    hdri['strength']*=gain['peak']*opt['highlight_weight']
    hdri['return']*=gain['floor']
    groups=patches(view)
    reference=summary(photo,groups)
    actual=summary(initial,groups)
    hues=[]
    for side,parts in groups.items():
        for name in ('iris','sclera','pupil'):
            if not (name in reference[side] and name in actual[side]):
                continue
            aim=reference[side][name]
            previous=actual[side][name]
            color=tint(aim['mid'],previous['mid'])
            if name=='pupil':
                hues.append(color)
            else:
                key=name.capitalize()+'.'+side
                old=settings['color_gain'].get(key,[1.,1.,1.])
                settings['color_gain'][key]=np.array(old)*color**opt['tint_amount']
                if name=='iris':
                    # Only the pigment is changed, never the occluding pupil or ray directions.
                    value=(aim['y']+.7)/(previous['y']+.7)
                    prior=settings['iris_gain'].get(side,1.)
                    settings['iris_gain'][side]=np.clip(prior*(value**.85)*1.13,.69,opt['iris_max_gain'])
    for lamp in cfg['eyes']['lights']:
        lamp[3]*=opt['lamp_gain']
    if hues:
        hdri['illuminant']=np.mean(hues,axis=0)
    return dict(settings=opt,comparison=source.name,desired=desired,from_render=observed,
               difference=gain,material=settings)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    ref=view['rgb'].astype('f')/255.
    target=reflections(ref,view)
    def error(location,stats):
        img=load_rgb(location/'matched.png',ref.shape[1::-1])
        series=reflections(img,view)
        m=stats['regions']['eyes']
        terms=[distance(series,target),m['delta_e76'],stats['regions']['periocular']['delta_e76'],
                   abs(m['luma_render']-m['luma_photo'])]
        return dict(cost=np.dot(terms,read(ROOT/'configs/clear_eye.json')['weights']),terms=terms,
                    per_eye=series)
    baseline=WORK/'p45_eyelight'
    a=error(parent,before)
    b=error(baseline,read(baseline/'metrics.json'))
    c=error(folder,after)
    # The second score records progress within the lighting branch. Admit that
    # branch only after the re-metered scene is competitive with the incumbent.
    local=(c['cost']<a['cost'] or (c['cost']<b['cost']*.937 and c['cost']<a['cost']*1.046))
    return local,dict(baseline=a,probe=b,actual=c)
