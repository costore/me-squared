"""Shape the catchlight by changing a real studio softbox. Keep power and transform fixed."""
import numpy as np
from .common import read,write,digest,ROOT
OPT=read(ROOT/'configs/eye-source.json')


def candidates(profile,opt=OPT,which='eyelight'):
    if which not in ('eyelight','companion'):
        raise ValueError('Invalid source')
    basis=profile.get(which)
    if not basis:
        return []
    options=[basis]
    for shape,a,b in opt['sizes' if which=='eyelight' else 'lower']:
        if shape not in ('ELLIPSE','RECTANGLE') or not 20<=min(a,b)<=max(a,b)<=245:
            raise ValueError('Unexpected softbox design')
        spec=dict(basis,shape=shape,size=[a*.001,b*.001])
        if spec not in options:
            options.append(spec)
    return options


def expose(model,lab,shot,lights,views=('eye',),render=False,forced=False,which='eyelight'):
    from .runtime import blender
    from .production_batches import on
    from .pixel_audit import file
    request=lab/'request.json'
    trials=[dict(view=name,light=panel) for name in views for panel in lights]
    data=dict(model=digest(model),which=which,basis=lights[0],shot=shot,trials=trials,
                     worker=digest(ROOT/'scripts/probe_eye_source.py'))
    if render and not request.exists():
        write(request,data)
    if read(request)!=data:
        raise ValueError('Changed photographic setup')
    images=[lab/f'{i:03d}.png' for i in range(len(trials))]
    if render and any(not p.with_suffix('.receipt').is_file() for p in images):
        blender('Iris panel calibration','probe_eye_source',lab,file=model,log=lab/'cycles.log')
    output={name:[] for name in views}
    known={}
    devices=set()
    failed=False
    for i,(path,trial) in enumerate(zip(images,trials,strict=True)):
        meta=path.with_suffix('.json')
        camera=read(meta)
        key=trial['view']
        if (read(path.with_suffix('.receipt'))!=dict(request=digest(request),trial=trial,index=i,image=digest(path),
              camera=digest(meta),seed=shot['seed']) or camera['eye']!='Portrait • '+key.removeprefix('bare_')
              or camera['samples']!=shot['samples'] or max(camera['resolution'])!=shot['edge']
              or camera['transform']!='AgX' or camera['scene']!='01 • Portrait' or camera['device'] not in ('CPU','GPU')):
            raise ValueError('Unidentified light or camera')
        pose=[camera[k] for k in ['version','eye','lens_mm','focus_m','camera_matrix','resolution']]
        if known.setdefault(key,pose)!=pose:
            raise ValueError('Unpaired camera')
        devices.add(camera['device'])
        if not file(path)['ok']:
            failed=True
        output[key].append(path)
    if failed or len(devices)>1:
        if forced:
            raise ValueError('Corrupt chroma or mixed device in an eye-light comparison')
        with on('CPU'):
            return expose(model,lab/'cpu',shot,lights,views,render,True,which)
    return output


def quality(rgb,mask,limits=OPT['iris']):
    """Quantify a macroscopic highlight, dark iris visibility and clipping in display RGB."""
    import cv2 as cv
    from .glare import details
    if (mask.dtype!=bool or mask.sum()<300 or rgb.shape!=(*mask.shape,3)
            or not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>1.00001):
        raise ValueError('Expected calibrated colour and visible iris')
    readings=details(rgb,mask)
    y=rgb@np.array([.27,.64,.09],'f')
    seen=(y>limits['threshold'])&mask
    count,label,areas,_=cv.connectedComponentsWithStats(seen.astype('u1'))
    idx=np.argmax(areas[1:,cv.CC_STAT_AREA])+1 if count>1 else None
    largest=(label==idx) if idx else np.zeros(seen.shape,bool)
    area=largest.sum()/mask.sum()
    coords=np.column_stack(np.where(largest))
    ratio=0.
    if len(coords)>=6:
        variance=np.linalg.eigvalsh(np.cov(coords.T))
        ratio=np.sqrt(max(0.,variance[0])/max(1.e-8,variance[1]))
    peak=readings['peak']
    overflow=np.sum(y[mask]>limits['clip'])
    safe=(limits['coverage'][0]<=area<=limits['coverage'][1] and
          limits['peak'][0]<=peak<=limits['peak'][1] and overflow==0 and
          readings['median']>=limits['minimum_median'] and readings['near_black']<=limits['maximum_black'])
    cost=(abs(peak-limits['target'])+.43*abs(ratio-limits['ratio'])+
          .05*abs(np.log(max(.0001,area)/limits['goal']))+7*readings['cost']+
          .30*readings['near_black'])
    return dict(eligible=bool(safe),loss=float(cost),fraction=float(area),minor_major=float(ratio),
                clipped=int(overflow),eye=readings)


def observe(path,limits=OPT['iris']):
    from .glare import area_from_pose
    from .rear_fill import rgb
    photo=rgb(path)/255.
    mask=area_from_pose(read(path.with_suffix('.json')))
    return quality(photo,mask,limits)


VIEWS=('eye','front','bare_front','left45','right45','left90','right90','back')


def improved(basis,trial,opt=OPT['acceptance']):
    a=basis['eye']
    b=trial['eye']
    return bool(trial['eligible'] and trial['loss']<=basis['loss']-opt['improvement']
        and b['cost']<=a['cost'] and b['cluster']<=.038
        and b['median']>=a['median']*opt['min_contrast']
        and b['active']<=a['active']+opt['active_growth']
        and b['near_black']<=a['near_black']+opt['black_increase']
        and trial['fraction']>=basis['fraction']*opt['min_fraction'])


def nominate(metrics,opt=OPT['acceptance']):
    viable=[i for i in range(1,len(metrics)) if improved(metrics[0],metrics[i],opt)]
    return min(viable,key=lambda i:metrics[i]['loss'],default=None)


def gate(local,views,checks):
    return bool(local and set(views)==set(VIEWS) and all(v['ok'] for v in views.values())
        and set(checks)=={'glare','edges','preserved'} and all(checks.values()))


def compare(pairs,profile,opt=OPT):
    """Repeat eight complete exposures. The fitted glasses are potential secondary reflectors."""
    from . import rear_fill as rear
    guard=opt['acceptance']
    if set(pairs)!=set(VIEWS) or any(len(rows)!=2 for rows in pairs.values()):
        raise ValueError('Each studio angle must be paired')
    if any(read(path.with_suffix('.json'))['version']!=profile.name for paths in pairs.values() for path in paths):
        raise ValueError('Foreign model in eye test')
    report=rear.compare(pairs,profile)
    limits=report['protected']
    limits['back']=rear.delta(*[rear.rgb(p) for p in pairs['back']],'back',
                              dict(checks=dict(back=guard['back_limits'])))
    optics=report['optics']
    readings=[observe(p,opt['iris']) for p in pairs['eye']]
    checks=dict(glare=bool(optics['glare'][1]<=optics['glare'][0]+guard['max_glare_gain']),
                edges=bool(optics['edges'][1]<=optics['edges'][0]+guard['max_edge_gain']),
                preserved=bool(optics['glint']['shift_px']<=opt['proof']['edge']*guard['centre_shift']))
    return dict(limits=limits,checks=checks,measurements=readings,optics=optics,
                passed=gate(improved(*readings,guard),limits,checks))


def study(model,version,choice,lab,render=False,opt=OPT):
    """A single proposal fitted on a crop must survive new sampling and all studio views."""
    import json
    from .common import _plain
    source=read(choice)
    if source['profile']['name']!=source['best']:
        raise ValueError('A softbox requires a registered light profile')
    stages={}
    proposals=candidates(source['profile'],opt,'companion')
    proof=dict(source=digest(model),version=version.name,settings=opt,choice=digest(choice),
        light='companion',basis=source['profile'].get('companion'),chosen=None,measurements=stages,
        reason='no_companion')
    def record(key,lights,cameras=('eye',)):
        scope={'lower':'pilot','repeat':'repeat','qualified':'proof'}[key]
        runs=expose(model,lab/key,opt[scope],lights,
                    views=cameras,render=render,which='companion')
        files=[p for c in cameras for p in runs[c]]
        stages[key]=dict(folder=str(files[0].parent.relative_to(lab)),
             receipts=[digest(p.with_suffix('.receipt')) for p in files],
             readings=[observe(path,opt['iris']) for path in runs['eye']])
        return runs
    if proposals:
        record('lower',proposals)
        best=nominate(stages['lower']['readings'],opt['acceptance'])
        proof.update(index=best,reason='no_local_improvement')
        if best is not None:
            pair=[proposals[0],proposals[best]]
            record('repeat',pair)
            proof.update(reason='repeat')
            if improved(*stages['repeat']['readings'],opt['acceptance']):
                pairwise=record('qualified',pair,VIEWS)
                quality_report=compare(pairwise,version,opt)
                proof.update(retest=quality_report,reason='angle_checks')
                if quality_report['passed']:
                    proof.update(chosen=pair[1],reason='confirmed')
    result=json.loads(json.dumps(proof,default=_plain,allow_nan=False))
    target=lab/'decision.json'
    if render:
        print('Corneal lighting',result['reason'],result['chosen'],flush=True)
        write(target,result)
    if read(target)!=result:
        raise ValueError('Results do not reproduce the light acceptance decision')
    return result
