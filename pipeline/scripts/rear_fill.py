"""Expose the rear haircut while protecting the approved front light and optics."""
import numpy as np
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/rear-fill.json')


def check_image(frame):
    if (not isinstance(frame,np.ndarray) or frame.ndim!=3 or frame.shape[2]!=3 or
            min(frame.shape[:2])<216 or not np.isfinite(frame).all() or frame.min()<0 or frame.max()>255.):
        raise ValueError('Invalid portrait image')


def meter(frame,opt=OPT['metric']):
    """Use areas relative to frame height for either vertical or horizontal framing."""
    import cv2 as cv
    check_image(frame)
    y=cv.cvtColor(np.asarray(frame,'f'),cv.COLOR_RGB2GRAY)
    h,w=y.shape
    def crop(a,b,l,r):
        return y[round(h*a):round(h*b),round(w*.5+h*l):round(w*.5+h*r)]
    center=crop(.28,.58,-.12,.12)
    left=crop(.30,.57,-.221,-.139)
    right=crop(.30,.57,.139,.221)
    crown=crop(.109,.17,-.105,.105)
    if not all(q.size for q in (center,left,right,crown)):
        raise ValueError('Portrait is too narrow to meter')
    detail=center-cv.GaussianBlur(center,(0,0),1.35*h/1080.)
    energy=float(np.std(detail))
    middle=float(np.median(center))
    shoulder=float(np.percentile(crown,96))
    dark=float(np.mean(center<opt['floor']))
    asymmetry=float(abs(np.median(left)-np.median(right)))
    balance=float(middle-.5*(np.median(left)+np.median(right)))
    error=(abs(np.log((middle+4.)/(opt['level']+4.)))+.14*abs(balance)/opt['level']
           +.32*max(1.-energy/opt['detail'],0.)+.075*asymmetry/opt['level']
           +.23*max(0.,shoulder/opt['shoulder']-1.)+dark*.62)
    stats=dict(median=middle,dark=dark,detail=energy,peak=shoulder,side_difference=asymmetry,
         balance=balance,score=float(error))
    if 'neck' in opt:
        n=opt['neck']
        readings=np.array([np.mean(crop(z-.014,z+.014,-.035,.035)) for z in np.linspace(.78,.94,7)])
        low,peak=float(readings.min()),float(readings.max())
        slope=float(abs(np.diff(readings)).max())
        average=float(np.mean(readings))
        valid=n['range'][0]<=low<=peak<=n['range'][1] and slope<=n['max_slope']
        stats['neck']=dict(low=low,peak=peak,mean=average,slope=slope,ok=bool(valid))
        stats['score']+=.14*abs(np.log((average+4.)/(n['target']+4.)))+.08*slope/n['max_slope']
        stats['score']=float(stats['score'])
    return stats


def choose(rows,opt=OPT['metric']):
    if not rows:
        raise ValueError('Expected untreated rear exposure')
    lo,hi=opt['acceptable']
    eligible=[i for i,v in enumerate(rows[1:],1)
          if (lo<=v['median']<=hi and v['dark']<=opt['dark']
           and v['detail']>=opt['detail']*opt['contrast']
           and ('neck' not in opt or v['neck']['ok'])
           and v['score']<=rows[0]['score']-opt['improvement'])]
    return min(eligible,key=lambda i:rows[i]['score'],default=0)


def delta(base,trial,view,opt=OPT):
    import cv2 as cv
    check_image(base)
    check_image(trial)
    if base.shape!=trial.shape:
        raise ValueError('Different cameras in spill check')
    mean,peak=opt['checks'][view]
    k=max(13,round(base.shape[0]*.054))
    # Use a local mean of the signed changes, to discount uncorrelated grain.
    d=trial.astype('f')-base
    smooth=cv.GaussianBlur(d,(0,0),1.15)
    shift=float(np.mean(np.abs(smooth)))
    area=np.abs(cv.boxFilter(d,-1,(k,k)))
    avg=float(np.max(area))
    return dict(mean=shift,peak=avg,width=k,ok=bool(shift<=mean and avg<=peak))


def settings(opt=OPT):
    angular={}
    if 'nape' in opt:
        extra=opt['nape']
        if (set(extra)!={'position','focus','size','watts','spread','shape','color'}
             or any(len(extra[k])!=3 or not np.isfinite(extra[k]).all()
                    for k in ('position','focus','color'))
             or len(extra['size'])!=2 or not all(.12<=s<=2. for s in extra['size'])
             or extra['position'][1]<.32 or extra['position'][2]>=0.
             or extra['shape'] not in ('ELLIPSE','RECTANGLE')
             or not .017<=extra['spread']<=np.pi or not .01<=extra['watts']<=25.):
            raise ValueError('Invalid neck fill')
        angular['nape']=extra
    size=opt['size_m']
    if len(size)!=2 or not all(.12<=v<=2. for v in size):
        raise ValueError('Expected an area emitter with two positive dimensions in metres')
    if 'shape' in opt:
        if opt['shape'] not in ('ELLIPSE','RECTANGLE'):
            raise ValueError('Unrecognised rear panel shape')
        angular['shape']=opt['shape']
    if 'spread_degrees' in opt:
        angle=float(opt['spread_degrees'])
        if not 1.<=angle<=180.:
            raise ValueError('Incorrect angle of the area source')
        angular['spread']=float(np.deg2rad(angle))
    return [None]+[dict(watts=w,position=[c*.001 for c in p],focus=opt['focus_m'],
                     color=opt['linear_rgb'],size=opt['size_m'],**angular)
                   for p in opt['position_mm'] for w in opt['power_w']]


def rgb(path):
    import cv2 as cv
    image=cv.imread(str(path),-1)
    if image is None or image.dtype!=np.uint16:
        raise ValueError('Use 16-bit Cycles comparison frames')
    return np.ascontiguousarray(image[:,:,::-1],dtype='f')/257.


def exposures(model,folder,shot,trials,render=False,forced=False):
    from .runtime import blender
    from .production_batches import on
    from .pixel_audit import file
    request=dict(shot=shot,trials=trials,model=digest(model),
               worker=digest(ROOT/'scripts/probe_rear_fill.py'))
    spec=folder/'request.json'
    if render and not spec.exists():
        write(spec,request)
    if read(spec)!=request:
        raise ValueError('Changed backlight schedule')
    paths=[folder/f'{i:03d}.png' for i in range(len(trials))]
    if render and not all(p.with_suffix('.receipt').is_file() for p in paths):
        blender('Backlight measurement','probe_rear_fill',folder,file=model,log=folder/'cycles.log')
    roles={}
    devices=set()
    chroma=[]
    for i,(path,trial) in enumerate(zip(paths,trials,strict=True)):
        meta=path.with_suffix('.json')
        info=read(meta)
        mark=read(path.with_suffix('.receipt'))
        view=trial['view']
        if (mark!=dict(request=digest(spec),image=digest(path),metadata=digest(meta),
                       index=i,trial=trial,seed=shot['seed'],isolated=True)
                or info['samples']!=shot['samples'] or max(info['resolution'])!=shot['height']
                or info['transform']!='AgX' or info['scene']!='01 • Portrait' or
                info['device'] not in ('CPU','GPU') or (forced and info['device']!='CPU')):
            raise ValueError('Different studio, light or camera '+str(path))
        if info['eye']!='Portrait • '+view.removeprefix('bare_'):
            raise ValueError('Invalid studio view '+view)
        devices.add(info['device'])
        if not file(path)['ok']:
            chroma.append(path.name)
        view_data={key:info[key] for key in ('camera_matrix','lens_mm','resolution','focus_m')}
        if roles.setdefault(view,view_data)!=view_data:
            raise ValueError('Mismatched camera '+view)
    if chroma or len(devices)!=1:
        if forced or not OPT['retry_cpu']:
            raise ValueError('Incomparable back panel renders')
        if render:
            print('Re-measuring the entire series on CPU',folder,sorted(devices),chroma,flush=True)
        with on('CPU'):
            return exposures(model,folder/'cpu',shot,trials,render,True)
    return paths


def pilot(model,lab,render=False,opt=OPT):
    setups=settings(opt)
    trials=[dict(view='back',lamp=src) for src in setups]
    paths=exposures(model,lab/'pilot',opt['pilot'],trials,render)
    stats=[meter(rgb(p),opt['metric']) for p in paths]
    choice=choose(stats,opt['metric'])
    record=dict(lamps=setups,readings=stats,choice=choice,model=digest(model),
                proofs=[digest(p.with_suffix('.receipt')) for p in paths],
                folder=str(paths[0].parent.relative_to(lab)))
    if render:
        print('Rear panel candidate',choice,flush=True)
        for i,v in enumerate(stats):
            print(i,np.round([v[k] for k in ['median','dark','detail','peak','side_difference','balance','score']],4),flush=True)
        write(lab/'pilot.json',record)
    if record!=read(lab/'pilot.json'):
        raise ValueError('Different backlight measurements')
    return record


def approve(comparisons,optics,rear_improved,opt=OPT):
    if set(comparisons)!=set(opt['checks']):
        raise ValueError('All head views must be paired')
    limits=opt['reflections']
    return bool(rear_improved and all(v['ok'] for v in comparisons.values()) and
          0.<=optics['glint']['cost']<=limits['corners'] and
          all(0<=optics[k][1]<=optics[k][0]+limits[k] for k in ('glare','edges')))


def compare(pairs,profile,opt=OPT):
    from . import lens_edge
    from .exchange_meter import cornea
    from .studio_quality import aligned,apertures,proof
    with np.load(profile/'optics.npz') as src:
        rims=src['rims']
    protected={}
    for name in opt['checks']:
        protected[name]=delta(*[rgb(p) for p in pairs[name]],name,opt)
    measures=dict(glare=[],edges=[])
    for path,base in zip(pairs['front'],pairs['bare_front'],strict=True):
        meta=read(path.with_suffix('.json'))
        if meta['version']!=profile.name:
            raise ValueError('A different profile owns this optical section')
        aligned(meta,read(base.with_suffix('.json')))
        masks=apertures(meta,rims)
        front=rgb(path)/255.
        control=rgb(base)/255.
        measures['glare'].append(float(proof(front,control,masks)['cost']))
        measures['edges'].append(float(lens_edge.assess(front,control,masks)['cost']))
    measures['glint']=cornea(*[rgb(path)/255. for path in pairs['eye']])
    rear=[meter(rgb(p),opt['metric']) for p in pairs['back']]
    accepted=approve(protected,measures,choose(rear,opt['metric'])==1,opt)
    return dict(accepted=accepted,protected=protected,optics=measures,rear=rear)


def interpolate(probe,opt=OPT):
    """Bracket power by true measured luminance, with no extrapolation."""
    source=probe['lamps']
    values=probe['readings']
    if source!=settings(opt) or len(values)!=len(source):
        raise ValueError('Unexpected rear panel calibration')
    target=opt['metric']['level']
    steps=len(opt['power_w'])
    result=[]
    for start in range(1,len(values),steps):
        curve=np.array([v['median'] for v in values[start:start+steps]])
        if np.any(np.diff(curve)<=0.) or not curve[0]<target<curve[-1]:
            continue
        j=start+int(np.searchsorted(curve,target))
        a,b=j-1,j
        lower,higher=values[a]['median'],values[b]['median']
        ratio=(target-lower)/(higher-lower)
        power=(1.-ratio)*source[a]['watts']+ratio*source[b]['watts']
        # A physical grid concentrates this source into a much smaller solid angle.
        # Use relative separation there so low-power refinements are still measured.
        gap=min(.035,.015*power)
        if min(abs(source[k]['watts']-power) for k in (a,b))<gap:
            continue
        result.append(dict(lamp=dict(source[a],watts=float(power)),between=[a,b]))
    return result


def refine(model,lab,render=False,opt=OPT):
    original=pilot(model,lab,render,opt)
    extra=interpolate(original,opt)
    trials=[dict(view='back',lamp=None)]
    if original['choice']:
        trials.append(dict(view='back',lamp=original['lamps'][original['choice']]))
    trials.extend(dict(view='back',lamp=spec['lamp']) for spec in extra)
    paths=exposures(model,lab/'refine',opt['refine'],trials,render)
    values=[meter(rgb(p),opt['metric']) for p in paths]
    picked=choose(values,opt['metric'])
    record=dict(calibration=digest(lab/'pilot.json'),lamps=[t['lamp'] for t in trials],weights=extra,
             readings=values,choice=picked,proofs=[digest(p.with_suffix('.receipt')) for p in paths],
             folder=str(paths[0].parent.relative_to(lab)))
    if render:
        write(lab/'refine.json',record)
        print('Measured interpolation',picked,flush=True)
        for j,t in enumerate(values):
            print(j,np.round([t[k] for k in ('median','detail','dark','balance','score')],4),flush=True)
    if read(lab/'refine.json')!=record:
        raise ValueError('Different refinement exposures')
    return record


def study(model,lab,profile,render=False,opt=OPT):
    probe=refine(model,lab,render,opt)
    i=probe['choice']
    decision=dict(source=digest(model),profile=profile.name,calibration=digest(lab/'refine.json'),
                  settings=opt,chosen=None)
    if i:
        trial=probe['lamps'][i]
        views=['back',*opt['checks']]
        pairs=[dict(view=key,lamp=lamp) for key in views for lamp in (None,trial)]
        paths=exposures(model,lab/'qualified',opt['proof'],pairs,render)
        matched={k:paths[j*2:j*2+2] for j,k in enumerate(views)}
        result=compare(matched,profile,opt)
        decision.update(pair=result,chosen=trial if result['accepted'] else None,
            folder=str(paths[0].parent.relative_to(lab)),proofs=[digest(p.with_suffix('.receipt')) for p in paths])
        if render:
            print('Front protection',result['protected'],flush=True)
            print('Reflections',result['optics'],flush=True)
    if render:
        write(lab/'decision.json',decision)
        print('Backlight retained',decision['chosen'],flush=True)
    if decision!=read(lab/'decision.json'):
        raise ValueError('Rear panel approval is not reproducible')
    return decision
