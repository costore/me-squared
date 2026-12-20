"""Compare shaft contrast in the scalp region across real, camera-matched exposures."""
from copy import deepcopy
import numpy as np
from .common import ROOT,read

SET=read(ROOT/'configs/studio-weave.json')


def meter_plan(profile,opt=SET):
    """Keep the lower catchlight in the fixed group and isolate the upper one."""
    from .portrait_meter import OPT
    source=deepcopy(profile)
    if not {'eyelight','companion'}<=source.keys():
        raise ValueError('Missing calibrated eye lighting')
    upper=source.pop('eyelight')
    if upper.get('shape','RECTANGLE')!='RECTANGLE' or upper.get('transmit',True)!=True:
        raise ValueError('Expected a transmitting rectangular upper panel')
    settings=dict(OPT,**{k:opt[k] for k in ('percent','samples','seed','ambient')},
        set=opt['bank'],panel_power=upper['power'],panel_color=upper['color'],minimum_panels=1)
    return settings,source,[upper]


def measurement_style(row,power,opt=SET):
    from .portrait_meter import SOLVE
    look,side,slope,contrast,offset,toe,eyelight,lens,stop,hair=row
    spec=dict(SOLVE,**opt['fit'],weights=dict(SOLVE['weights'],hair=hair))
    style=dict(look=look,key_side=side,side=slope,contrast=contrast,luminance=offset,toe=toe,
           iris_gain=eyelight,lens=lens,stop=stop,panel=0,tint=opt['tint'],
           panel_watt=[power*x for x in opt['eye_scale']])
    return spec,style


def statistics(gray,mask,sigma,opt=SET['guard']):
    import cv2 as cv
    if (gray.ndim!=2 or mask.shape!=gray.shape or mask.dtype!=bool
          or sigma<=0. or not np.isfinite(gray).all()):
        raise ValueError('Invalid hair measurement')
    n=int(mask.sum())
    if n<opt['min_pixels']:
        return None
    g=gray.astype('f')
    p10,mid,p90=np.percentile(g[mask],[10,50,90])
    high=g-cv.GaussianBlur(g,(0,0),sigma)
    return dict(p10=float(p10),median=float(mid),p90=float(p90),n=n,
                detail=float(np.sqrt(np.mean(high[mask].astype('d')**2))))


def penalty(ref,actual,opt=SET['guard']):
    if ref is None and actual is None:
        return 0.
    if ref is None or actual is None or ref['n']!=actual['n']:
        raise ValueError('Mismatched hair regions')
    # A different light direction legitimately changes tonal range and sharpness.
    # Penalize strong departures in either direction while leaving a dead band.
    excursion=lambda k,limit:max(0.,abs(actual[k]-ref[k])-limit)
    return sum(w*excursion(k,limit) for k,limit,w in
              zip(['p10','median','p90','detail'],opt['headroom'],opt['influence'],strict=True))/255.


def rim(source,strip,kicker):
    if not all(0.<=v<=1.5 for v in [strip,kicker]):
        raise ValueError('Invalid light fraction')
    result=deepcopy(source)
    for key,factor in [('Strip',strip),('Kicker',kicker)]:
        result['lights'][key][2]*=factor
    return result


def region(view,opt):
    import cv2 as cv
    from .evaluate import sample_regions
    w=view['row']['face_width_px']/710.
    margin=max(1,round(w*opt['erosion']))
    mask=sample_regions(view)['hair']
    inner=cv.erode(mask.astype('u1'),np.ones((margin*2+1,)*2,'u1'))>0
    return inner,w*opt['sigma']


def experiment(version,name,backend='HIP'):
    from .analyze_photos import selected
    from .common import CP,ROOT,read,write,digest
    from .production_batches import on
    from .runtime import blender
    from pathlib import Path
    import cv2 as cv
    from shutil import copyfile
    view=selected()[0]
    opt=read(ROOT/'configs/studio-hair.json')
    place=CP/'16_portraits'/name
    base=CP/'rehearsal/colour-return'/version/name
    base.mkdir(exist_ok=True,parents=True)
    src=place/'portrait.blend'
    model=base/'portrait.blend'
    if not model.exists():
        copyfile(src,model)
    if read(place/'scene.json')['base']!=version:
        raise ValueError('Unexpected studio version')
    profile=read(place/'params.json')['profile']
    who=[profile['lights'][k][2] for k in ['Strip','Kicker']]
    mask,sigma=region(view,opt)
    h,w=mask.shape
    x,y,b,d=cv.boundingRect(mask.astype('u1'))
    end=min(h,y+round(d*opt['part']))
    pad=round(sigma*opt['margin']/opt['sigma'])
    crop=[max(x-pad,0),max(0,y-pad),min(w,x+b+pad),min(end+pad,h)]
    hh=opt['front_height']
    wh=[round(hh*.8),hh]
    crop2=np.rint(np.asarray(opt['front_box'])*(wh*2)).astype(int).tolist()
    frames=dict(matched=dict(size=[w,h],box=crop),front=dict(size=wh,box=crop2))
    plan=dict(source=digest(model),base=version,options=opt,rim=who,profile=profile,frames=frames)
    req=base/'plan.json'
    if req.exists() and read(req)!=plan:
        raise ValueError('Settings changed')
    write(req,plan)
    with on(backend):
        blender('Strip and kicker '+name,'probe_studio_hair',base,file=model,log=base/'cycles.log')
    mask[end:]=False
    a=cv.cvtColor(view['rgb'].astype('f'),cv.COLOR_RGB2GRAY)
    ref=statistics(a,mask,sigma)
    print('Measured',ref)
    rows={}
    for p in sorted(base.glob('*.png')):
        rec=read(p.with_suffix('.json'))
        if rec['sha']!=digest(p) or rec['sensor']!=digest(req):
            raise ValueError('Unexpected diagnostic')
        u,v,c,d=rec['region']
        img=cv.imread(str(p),-1)
        if img.dtype!=np.uint16 or img.shape[:2]!=(d-v,c-u):
            raise ValueError('Unexpected crop')
        gray=cv.cvtColor(img.astype('f')/257.,cv.COLOR_BGR2GRAY)
        if rec['view']=='matched':
            actual=statistics(gray,mask[v:d,u:c],sigma)
            rows[p.stem]=dict(observed=actual,penalty=penalty(ref,actual))
        else:
            original=cv.imread(str(base/'front-reference-pinhole.png'),-1)
            a=cv.cvtColor(original.astype('f')/257.,cv.COLOR_BGR2GRAY)
            center=np.zeros_like(a,bool)
            H,W=a.shape
            center[H*2//5:H*4//5,W*3//10:W*7//10]=True
            detail=abs(a-cv.GaussianBlur(a,(0,0),1.85))
            mask2=center&(cv.GaussianBlur(detail,(0,0),4.)>5.)
            rows[p.stem]=dict(observed=statistics(gray,mask2,1.85))
        print(p.stem,rows[p.stem])
    write(base/'measurements.json',dict(reference=ref,observations=rows,source=digest(req)))
    return base


def guard(view,pic,opt=SET['guard']):
    import cv2 as cv
    if pic.shape!=view['rgb'].shape or not np.isfinite(pic).all() or pic.min()<0. or pic.max()>1.:
        raise ValueError('Studio comparison requires registered 0–1 RGB')
    use,sigma=region(view,opt)
    def tone(im):
        return statistics(cv.cvtColor(im.astype('f'),cv.COLOR_RGB2GRAY),use,sigma,opt)
    ref,observed=tone(view['rgb']),tone(255.*pic)
    return dict(reference=ref,actual=observed,cost=float(opt['weight']*penalty(ref,observed,opt)))


def verified(check,opt=SET['guard']):
    try:
        ref,observed=check['reference'],check['actual']
        for record in (ref,observed):
            if record is not None and (not all(np.isfinite(list(record.values())))
                    or record['n']<opt['min_pixels'] or record['detail']<0.
                    or not 0.<=record['p10']<=record['median']<=record['p90']<=255.001):
                return False
        return abs(check['cost']-opt['weight']*penalty(ref,observed,opt))<1.e-9
    except (TypeError,ValueError,KeyError):
        return False


def rigs(source,lab,candidates,render=False,opt=SET):
    """Use a second transport measurement on the parent, prioritizing the hair silhouette.

    All generated rigs still require a full portrait exposure, a glare control,
    the nine alignments and the independently rendered eye macro.
    """
    from .common import CP,write,digest
    from . import portrait_meter as m
    original=next((x for x in candidates if x['name']==opt['anchor']),None)
    if not original or not original.get('eyelight') or not original.get('companion'):
        return []
    settings,anchor,panels=meter_plan(original,opt)
    camera=read(CP/'03_relief/fit.json')['cameras'][0]
    lab.mkdir(exist_ok=True,parents=True)
    m.capture(source,lab,anchor,[camera['width'],camera['height']],panels,settings,render)
    doc=read(lab/'spec.json')
    lamps=doc['lamps']
    inputs=dict(groups=digest(lab/'groups.json'),color=digest(lab/'display.json'),design=opt)
    view=lut=None
    answer=[]
    for i,row in enumerate(opt['styles']):
        spec,style=measurement_style(row,settings['panel_power'],opt)
        path=lab/('rig-%02d.json'%(i+1))
        if render and not path.is_file():
            if view is None:
                from .analyze_photos import selected
                view=selected()[0]
                lut=m.responses(lab)
            parts=m.measurements(lab,view,spec)
            train,test=(m.desired(s,style,lut[style['look']]) for s in parts)
            result=m.choose_rig(train,test,lamps,m.constraint(style,lamps,spec))
            support=[p['support'] for p in parts]
            write(path,dict(inputs=inputs,index=i,measured=result,support=support))
            print('Scalp light',i+1,result['choice'],result['fit'],result['test'],flush=True)
        rec=read(path)
        if rec['inputs']!=inputs or rec['index']!=i:
            raise ValueError('Different photometry for hair')
        candidate=m.recreate(i,doc,style,rec['measured'],spec)
        answer.append(dict(candidate,f_stop=style['stop'],name='strand_%02d'%(i+1)))
    schedule=lab/'solutions.json'
    manifest=dict(inputs=inputs,profiles=answer)
    if render:
        write(schedule,manifest)
    elif read(schedule)!=manifest:
        raise ValueError('Unverified scalp metering profiles')
    return answer
