"""Measure the actual refracted boundary and test a smooth stromal-to-sclera transition."""
import numpy as np
import cv2 as cv
from .common import ROOT,OUT,CP,digest,read,write
from .journal import signature
from . import limbus as l,iris_clarity as ic,pupil_registration as pr,iris_flash as m

OPT=read(ROOT/'configs/limbal-tint.json')
PAGE=l.PAGE


def envelope(x,profile):
    width,*floor=profile
    if (not .05<width<1.1 or len(floor)!=3 or not all(.001<=k<=1. for k in floor)
              or not np.isfinite(x).all()):
        raise ValueError('Invalid light transition')
    t=np.clip(x/width,0.,1.)
    return np.array(floor)+(1.-np.array(floor))*(t*t*(3.-2.*t))[...,None]


def guard(base,new):
    limits=OPT['safety']
    area=base['arcs']
    if set(area)!={'inner','outer','bottom'} or set(new['arcs'])!=set(area):
        raise ValueError('Both margins and lower region needed')
    strength={}
    for name,old in area.items():
        q=new['arcs'][name]
        if old['edge']<.1 or min(q['inner'],q['outer'],q['edge'],q['reversal'])<0:
            raise ValueError('Missing edge')
        strength[name]=dict(ratio=q['edge']/old['edge'],spike=q['reversal']-old['reversal'],
               deeper=abs(q['inner']-old['inner']),outside=abs(q['outer']-old['outer']))
    a,b=base['pupil'],new['pupil']
    score=float(np.mean([v['ratio'] for v in strength.values()]))
    approved=(score<=1.-limits['min_curve_drop'] and
              all(v['ratio']<=1.-limits['min_peak_drop'] and v['spike']<=limits['max_spike_grow']
                     and v['deeper']<=limits['max_inside'] and v['outside']<=limits['max_outside']
                  for v in strength.values()) and new['detail']>=limits['detail']
              and b['dark']<=a['dark']+limits['max_black_change'] and abs(b['glint']-a['glint'])<=limits['max_glint_delta']
              and new['changes']<=limits['max_shift'] and new['iris_mae']<=limits['max_iris_mae'])
    value=score+.033*np.mean([q['reversal'] for q in new['arcs'].values()])+.012*new['iris_mae']
    return dict(relative=score,cost=float(value),checks=strength,approved=bool(approved))


def prepare(key):
    from .runtime import blender
    doc=read(ic.PAGE/'macro.json')
    if not doc['approved'] or not read(PAGE/'original.json')['approved']:
        raise ValueError('Macro exposure was not accepted')
    model=OUT/'options/macro/digital_human_eye.blend'
    original=read((ROOT/doc['model']).with_name('model.json'))
    if original['model']!=digest(model):
        raise ValueError('Unregistered flash')
    script=lambda k:digest(ROOT/'scripts'/(k+'.py'))
    recipe=OPT['profiles'][key]
    if recipe is not None:
        envelope(np.array([0.,1.]),recipe)
    settings=dict(name=key,source=original['model'],profile=recipe,pose=original['pose'],
          worker=script('probe_limbal_tint'),bench=script('probe_ring_portrait'),frame=script('probe_iris_flash'))
    root=l.WORK/'exposures'/(key+'-'+signature(None,settings,[])[:12])
    target=root/'plan.json'
    if not target.is_file():
        write(target,settings)
    if read(target)!=settings:
        raise ValueError('Changed material')
    if not (root/'saved.json').exists():
        blender('Surface '+key,'probe_limbal_tint','prepare',target,file=model,log=root/'assembly.log')
    record=read(root/'saved.json')
    copy=root/'portrait.blend'
    if record['plan']!=digest(target) or record['sha']!=digest(copy):
        raise ValueError('Missing material')
    for k,v in record['surface'].items():
        bounds=OPT['sclera_radius_limit']
        if not bounds[0]<=v['model']['globe_mm']<=bounds[1]:
            raise ValueError('Changed sclera radius')
        for name,curve in v['nodes'].items():
            a=v['model']['inner_mm']
            expected=[a,a+recipe[0],*v['model']['profile'][name]]
            if not np.allclose(curve,expected,atol=1.e-6):
                raise ValueError('Incorrect material falloff')
    return copy,settings,record


def expose(k,stage):
    from .runtime import blender
    from .pixel_audit import file
    from .production_batches import preferred
    path,spec,record=prepare(k)
    plan=dict(worker=spec['worker'],model=record['sha'],capture=OPT[stage],
         pose=spec['pose'],backend=preferred())
    folder=path.parent/(stage+'-'+signature(None,plan,[])[:10])
    doc=folder/'capture.json'
    if not doc.exists():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Unverified camera for tissue test')
    if not (folder/'receipt.json').exists():
        blender('Limbal '+stage+' '+k,'probe_limbal_tint','shoot',doc,file=path,log=folder/'shot.log')
    frame=read(folder/'receipt.json')
    photo=folder/'eye.png'
    if (frame['input']!=digest(doc) or frame['image']!=digest(photo)
        or frame['spp']!=plan['capture']['samples'] or frame['seed']!=plan['capture']['seed']
        or not file(photo)['ok']):
        raise ValueError('Changed exposure')
    return m.rgb16(photo),dict(model=path.relative_to(ROOT),source=record['sha'],
           frame=photo.relative_to(ROOT),proof=frame)


def compare(first,b,classes,width,bounds):
    if (first.shape!=b.shape or first.shape[:2]!=(bounds[3]-bounds[1],bounds[2]-bounds[0])):
        raise ValueError('Inconsistent camera')
    photo=l.photograph(b,classes,width,bounds)
    pigment=np.where(classes>2,0,classes).astype('u1')
    aperture=pr.mask(pigment,width,bounds)
    deep=aperture==1
    padding=round(55*width/4096.)
    k=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*padding+1,)*2)
    others=cv.dilate((aperture>0).astype('u1'),k)==0
    delta=cv.absdiff(b,first)
    if min(np.count_nonzero(deep),np.count_nonzero(others))<3000:
        raise ValueError('Incomplete pupil or periphery')
    return dict(arcs=photo,iris_mae=float(delta[deep].mean()*255.),
                changes=float(delta[others].mean()*255.),detail=ic.band(first,b,aperture,width),
                pupil=pr.measure(ic.luminance(b),aperture))


def series(stage,keys):
    from .production_batches import on
    cv.setNumThreads(2)
    _,classes,radii=l.geometry()
    config=OPT[stage]
    def meter(a,b):
        return compare(a,b,classes,config['width'],config['crop'])
    origin,source=expose('control',stage)
    baseline=meter(origin,origin)
    table={}
    for k in keys:
        image,note=expose(k,stage)
        if source['proof']['engine']!=note['proof']['engine']:
            print('Recheck entire stage on CPU',flush=True)
            with on('CPU'):
                return series(stage,keys)
        r=meter(origin,image)
        score=guard(baseline,r)
        table[k]=dict(metrics=r,profile=OPT['profiles'][k],exposure=note,tests=score)
        entry=dict(calibration=digest(PAGE/'projection.json'),before=source,baseline=baseline,after=table[k])
        write((ROOT/note['frame']).with_name('measurement.json'),entry)
        print('Transition',stage,k,*(round(z,3) for z in [score['relative'],score['cost'],
              r['iris_mae'],r['detail'],r['changes']]),score['approved'],flush=True)
    choices=sorted([k for k,v in table.items() if v['tests']['approved']],key=lambda k:table[k]['tests']['cost'])
    result=dict(input=digest(PAGE/'projection.json'),source=source,baseline=baseline,trials=table,
                accepted=choices,settings=config)
    write(PAGE/(stage+'.json'),result)
    return choices


def study():
    short=series('pilot',[name for name in OPT['profiles'] if name!='control'])
    keys=short[:OPT['confirm']]
    full=series('held',keys) if keys else []
    write(PAGE/'decision.json',dict(pilot=digest(PAGE/'pilot.json'),
            held=digest(PAGE/'held.json') if keys else None,choices=full))
    print('Limbal transition',full,flush=True)
    return full


if __name__=='__main__':
    study()
