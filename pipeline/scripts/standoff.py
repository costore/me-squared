"""Estimate spectacle vertex distance from cast shadow, preserving the frontal pinhole rays."""
import numpy as np
from .common import ROOT,CP,read,write,digest
WORK=CP/'feedback'
OPT=read(ROOT/'configs/standoff.json')


class Indeterminate(ValueError):
    pass


def offset(points,eye,step,depth,weight,opt=OPT):
    if isinstance(step,(list,tuple)):
        from .pantoscopic import tilt
        return tilt(points,eye,step,depth,weight)
    if (step<min(opt['steps_mm'])-.0001 or abs(step)>opt['step_limit'] or depth<=0. or
            abs(step/depth)>opt['max_spread'] or not np.isfinite(points).all() or
            np.min(weight)<0. or np.max(weight)>1.):
        raise ValueError('Outside admissible frame depth')
    return points+(eye-points)*(np.asarray(weight)[...,None]*step/depth)


def bend(num,interval):
    lo,hi=interval
    a=np.clip((np.linspace(0.,1.,num)-lo)/(hi-lo),0.,1.)
    return (1.-a)**2*(1.+2.*a)


def factor(name,num,sections,opt=OPT):
    part=name.split('.')[0]
    if part in ('Pad screw','Pad socket','Nose rest','Earpiece'):
        return np.zeros(num)
    if part=='Pad arm' and num>=92*20 and num%20==0:
        # saddle.fit_weld resamples each side by arc length. Its final
        # twenty-sided sections replace the initial fourteen-sided stock.
        return np.repeat(bend(num//20,opt['pad_bend']),20)
    if part in ('Temple','Pad arm'):
        if num%sections or num//sections!=14:
            raise ValueError('Unexpected metal bend construction')
        return np.repeat(bend(sections,opt['temple_bend' if part=='Temple' else 'pad_bend']),num//sections)
    if part not in ('Eyewire','Bridge','Inner bevel','Lens','Hinge','Pivot pin'):
        raise ValueError('Unknown optical component '+name)
    return np.ones(num)


def guides(source,eye,step,depth,opt=OPT):
    state={}
    for k,p in source.items():
        if k=='radii':
            state[k]=p*(1.-step/depth)
            continue
        w=1.
        if k=='supports':
            w=bend(p.shape[1],opt['pad_bend'])
        if k=='temples':
            count=opt['transition']
            w=np.r_[bend(count,opt['temple_bend']),np.zeros(p.shape[1]-count)]
        state[k]=offset(p,eye,step,depth,w,opt)
    return state


def choose(rows,opt=OPT):
    ref=rows[0]['fit']
    def loss(i):
        row=rows[i]
        k=row['fit']
        return (.40*k['error']/ref['error']+.26*k['shadow']/ref['shadow']+
                .215*k['streak']/ref['streak']+.125*k['edge']/ref['edge']+
                opt['penalty']*abs(row['step']))
    return min(range(len(rows)),key=loss)


def passed(a,b,opt=OPT):
    return all(b[k]<=a[k]*opt['gate'][k] for k in ('error','edge','streak','shadow','wider'))


def plan(src,view,opt=OPT):
    from .camera import Camera
    from .waterline import border
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    with np.load(src/'optics.npz') as z:
        geometry=dict(eye=cam.origin.tolist(),depth=float(cam.depth(z['bridge']).mean()),
                       focal=float(cam.f),supports=z['supports'].shape[1])
    marks=np.concatenate([row['path'] for row in view['ann']['nose_cast_edges']])
    scale=view['row']['face_width_px']/710.
    wh=list(view['rgb'].shape[1::-1])
    d=opt['padding']*scale
    lo=np.floor(marks.min(0)-[66.*scale+d,2.*d]).astype('i')
    hi=np.ceil(marks.max(0)+[66.*scale+d,45.*scale+d]).astype('i')
    box=np.r_[np.maximum(0,lo),np.minimum(wh,hi)].tolist()
    return dict(model=digest(src/'portrait.blend'),resolution=wh,geometry=geometry,
                box=box,border=border(box,wh),settings=opt)


def expose(src,lab,view,steps,samples,seed,opt=OPT,cpu=False):
    from .runtime import blender
    from .production_batches import on
    from .optical_series import check
    cfg=dict(plan(src,view,opt),trials=steps,samples=samples,seed=seed)
    if any(isinstance(x,(list,tuple)) for x in steps):
        from .pantoscopic import OPT as inclination
        cfg['inclination']=inclination
    doc=lab/'plan.json'
    if not doc.is_file():
        write(doc,cfg)
    if cfg!=read(doc):
        raise ValueError('Changed vertex distance experiment')
    if not (lab/'series.json').is_file():
        blender('Rim depth response','probe_standoff','study',lab,file=src/'portrait.blend',log=lab/'cycles.log')
    if check(lab,read(lab/'series.json')):
        return lab
    if cpu:
        raise ValueError('Mixed backends in vertex distance experiment')
    with on('CPU'):
        return expose(src,lab/'cpu',view,steps,samples,seed,opt,True)


def capture(src,lab,view,opt=OPT):
    return expose(src,lab/'depth',view,opt['steps_mm'],opt['samples'],opt['seed'],opt)


def applies(a,b):
    def region(cfg):
        return {k:t for k,t in cfg['optical_scene'].items() if k!='filament'}
    return (all(a[k]==b[k] for k in ('camera','light','material','glasses','eyes')) and region(a)==region(b))


def partition(shape,px,opt=OPT):
    y=np.indices(shape)[0]
    period=max(9,round(opt['hold_block']*px))
    held=(y//period+1)%4==2
    guard=max(1,round(px*opt['hold_guard']))
    edge=np.minimum(y%period,period-1-y%period)
    return (~held)&(edge>=guard),held


def score(ctx,image,opt=OPT):
    from scipy.ndimage import gaussian_filter1d
    # Horizontal samples stay inside one image strip. Do not smooth across
    # rows that belong to different subsets.
    px=ctx['px']
    discrepancy=image-ctx['photo']
    d=gaussian_filter1d(discrepancy,1.34*px,axis=1)
    detail=d-gaussian_filter1d(discrepancy,8.15*px,axis=1)
    values={}
    for key,subset in zip(('fit','held'),partition(image.shape,px,opt),strict=True):
        def metric(delta,mask):
            w=ctx[mask]*subset
            if w.sum()<8:
                raise Indeterminate('Shadow outside the calibrated front view')
            return float(255.*np.average(np.abs(delta),weights=w))
        gradient=metric(detail,'weight')
        shadow=metric(d,'weight')
        streak=metric(d,'streak')
        rest=metric(d,'rest')
        values[key]=dict(edge=gradient,shadow=shadow,streak=streak,wider=rest,
                   error=.46*shadow+.17*gradient+.20*streak+.17*rest)
    return values


def diagnostic(src,lab,view):
    from .spectacle_shadow import capture as measure,OPT as experiment
    from .shadow_profiles import assess
    from .production_batches import on
    import shutil
    # Re-use only an exact Blender source and the complete same-seed set.
    cached=CP/'rehearsal/occlusion'/src.name
    if (not (lab/'request.json').is_file() and (cached/'exposures.json').exists() and
            read(cached/'request.json')['model']==digest(src/'portrait.blend') and
            read(cached/'request.json')['settings']==experiment):
        verified=read(cached/'exposures.json')
        if all(digest(cached/(x['condition']+'.png'))==x['image'] for x in verified):
            shutil.copytree(cached,lab,dirs_exist_ok=True)
    with on('CPU'):
        measure(src,lab,view)
    return assess(src,lab,view)


def context(src,lab,view,opt=OPT):
    from .feedback import load_rgb
    from .shadow_profiles import bands
    from .spectacle_shadow import OPT as experiment
    from .evaluate import sample_regions
    from .regions import smooth,blur
    from .transport import LUMA
    base=lab/'components'
    report=diagnostic(src,base,view)
    a,b,u,v=report['box']
    rect=plan(src,view,opt)['box']
    if not (a>=rect[0] and b>=rect[1] and u<=rect[2] and v<=rect[3]):
        raise Indeterminate('Insufficient shared shadow field')
    crop=np.s_[b:v,a:u]
    original,clear=[load_rgb(base/(k+'.png'))[crop]@LUMA for k in ('original','no_rim_shadow')]
    scale=view['row']['face_width_px']/710.
    basis=np.maximum.reduce(bands(view,report['box'],experiment))
    projected=blur(clear-original,1.05*scale)
    # Only simulated film pairs determine the footprint. Target pixels are
    # never used to pick a side or to define a measurement mask.
    focus=smooth((projected-.032)/.15)*basis
    weights=np.maximum(basis,focus)
    skin=sample_regions(view)['skin'][crop].astype('f')
    rest=(1.-weights)*skin
    return dict(crop=crop,px=scale,photo=view['rgb'][crop].astype('f')/255.@LUMA,
                streak=focus,weight=weights,rest=rest,footprint=float(focus.sum()))


def stage(src,lab,ctx,view,shifts,samples,seed,opt=OPT):
    from .feedback import load_rgb
    from .transport import LUMA
    pack=expose(src,lab,view,shifts,samples,seed,opt)
    rows=[]
    for i,delta in enumerate(shifts):
        path=pack/f'{i:03d}.png'
        stats=score(ctx,load_rgb(path)[ctx['crop']]@LUMA,opt)
        rows.append(dict(step=delta,**stats,render=digest(path)))
        print('Vertex distance',delta,*[np.round(list(row.values()),3) for row in stats.values()],flush=True)
    return dict(rows=rows,series=digest(pack/'series.json'),device=read(pack/'series.json')[0]['device'])


def study(src,lab,view,opt=OPT):
    ctx=context(src,lab,view,opt)
    first=stage(src,lab/'depth',ctx,view,opt['steps_mm'],opt['samples'],opt['seed'],opt)
    rows=first['rows']
    i=choose(rows,opt)
    result=dict(calibration=src.name,footprint=ctx['footprint'],initial=first,chosen=i,step=rows[i]['step'],verified=False)
    if i and all(passed(rows[0][k],rows[i][k],opt) for k in ['fit','held']):
        second=stage(src,lab/'proof',ctx,view,[0.,rows[i]['step']],opt['check_samples'],opt['seed']+1,opt)
        a,b=second['rows']
        result.update(independent=second,verified=all(passed(a[k],b[k],opt) for k in ('fit','held')))
    write(lab/'choice.json',result)
    return result
