"""Use the measured change in occlusion to balance lower-lip bristles and the surrounding dermis."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import sub_labial as s,lower_tuft as t,root_pigment as pigment
from .regions import smooth

OPT=dict(s.OPT,**read(ROOT/'configs/tuft-tone.json'))


def volume(w,b,opt=OPT):
    support=np.asarray(opt['support'])
    if (b.shape!=(len(w),len(support)) or not np.all((w>=0.)&(w<=1.))
        or not np.allclose(b.sum(1),1.) or np.min(b)<0.):
        raise ValueError('Unregistered root-field coordinates')
    return w*smooth((b@support-.12)/.77)


def estimate(goal,plates,xy,px,amount,opt=OPT):
    # The same residual is applied only to the photographed side of the actual root surface.
    domain=t.envelope(xy,'core')+.17*sum(
        np.exp(-.5*((xy[...,1]-y)/7.2)**2-.5*(xy[...,0]/48.)**2) for y in (25.,68.))
    w=domain*(~t.split(xy))
    return s.fit(goal,plates,w,xy,amount,px,opt)


def check_changes(p,r,q,w):
    if (not np.array_equal(p,q) or r.shape!=w.shape or r.shape!=p.shape[:2]
            or not (r>0.).all() or not (w>0.).all() or not (w<=r).all()
            or not np.any(w<r) or np.min(w/r)<.25):
        raise ValueError('Fiber editing changed positions or exceeded the allowed taper')
    return dict(narrowed=int(np.sum((r>w).any(1))),positions=len(p)*p.shape[1],
                fixed_roots=len(p),minimum=float(np.min(w/r)))


def data(src,view,opt=OPT):
    ctx=t.f.geometry(src,view,'beard')
    sites=s.atlas(src,view,ctx,opt)
    sites['w']=volume(sites['w'],sites['b'],opt)
    if (sites['w']>.25).sum()<550:
        raise ValueError('Insufficient UV support for measured shafts')
    mid,px=s.origin(view)
    return ctx,sites,(ctx['cam'].project(ctx['p'])-.5-mid)/px


def recipe(src,folder,ctx,sites,positions,values,opt=OPT):
    p,r,c=ctx['p'],ctx['r'],ctx['c']
    trials=[]
    for i,(coefficient,strength) in enumerate(values):
        if not 0.<=strength<=1.:
            raise ValueError('Unbounded hair diameter')
        q,w,active=t.cut(p,r,positions,strength*np.asarray(opt['diameter']))
        info=check_changes(p,r,q,w) if strength else dict(fixed_roots=len(p),narrowed=0)
        coefficient=np.asarray(coefficient).reshape(len(opt['sites']),2)
        groom=t.f.store(folder/'curves',i,'beard',q,w,c,ctx['roots'],
                 dict(controls=[float(strength)],contacts=info))
        if np.any(coefficient):
            dest=folder/f'dermis-{i:02d}'
            stamp=s.texture(src/'albedo.png',dest,sites,coefficient,opt)
        else:
            stamp=dict(sha=digest(src/'albedo.png'))
            dest=src
        trials.append(dict(params=[i,coefficient.tolist(),float(strength)],groom=groom,
                       folder=dest.relative_to(CP).as_posix(),channels=dict(albedo=stamp)))
    return trials


def probes(src,lab,view,ctx,opt=OPT):
    values=[(np.tile(pair[:2],(len(opt['sites']),1)),pair[2]) for pair in opt['probes']]
    return recipe(src,lab/'calibration',*ctx,values,opt)


def regression(view,folder,opt=OPT):
    from .feedback import load_rgb
    (x,y,r,b),xy,_,_=s.footprint(view)
    plates=np.stack([load_rgb(folder/f'{i:03d}.png')[y:b,x:r] for i in range(len(opt['probes']))])
    goal=view['rgb'][y:b,x:r].astype('f')/255.
    _,px=s.origin(view)
    rows=[]
    estimates=[]
    for collapse,dose in opt['recipes']:
        if not (collapse or dose):
            rows.append((np.zeros((len(opt['sites']),2)),0.))
            continue
        solution,stats=estimate(goal,plates,xy,px,collapse,opt)
        if not stats['predicted']<stats['initial']:
            raise ValueError('Measurements do not support a local reflectance correction')
        rows.append((solution*dose,collapse))
        estimates.append(stats)
    return rows,estimates


def calibrate(src,lab,view,opt=OPT):
    from .production_batches import on
    ctx=data(src,view,opt)
    controls=probes(src,lab,view,ctx,opt)
    with on('CPU'):
        folder=s.capture(src,lab/'measurement',view,controls,'measurement',opt)
    rows,estimates=regression(view,folder,opt)
    report=dict(plan=digest(folder/'plan.json'),series=digest(folder/'series.json'),
            estimates=estimates,program=[[v.tolist(),float(q)] for v,q in rows],
            folder=folder.relative_to(lab).as_posix(),settings=opt,source=digest(src/'portrait.blend'))
    doc=lab/'calibration.json'
    if not doc.exists():
        write(doc,report)
    if read(doc)!=report:
        raise ValueError('Stale measured pigment')
    print('Observed, predicted and interaction',np.round([[v['initial'],v['predicted'],v['interaction']]
                for v in estimates],7),flush=True)
    return recipe(src,lab/'trials',*ctx,rows,opt)


def study(src,lab,view,opt=OPT):
    from .production_batches import on
    trials=calibrate(src,lab,view,opt)
    summary={}
    scores={}
    def batch(key,rows):
        with on('CPU'):
            path=s.capture(src,lab/key,view,rows,key,opt)
        plan=read(path/'plan.json')
        scores[key]=t.measures(view,path,plan)
        print(key,np.round([[row[q]['loss'] for q in ('fit','held')] for row in scores[key]],5),flush=True)
        summary[key]=dict(sha=digest(path/'series.json'),plan=digest(path/'plan.json'),
                 folder=path.relative_to(lab).as_posix(),measures=scores[key])
    for key in ['screen','print_screen']:
        batch(key,trials)
    i=t.elect(scores['screen'],scores['print_screen'])
    if i:
        print('Common profile',i,flush=True)
        for key in ['verification','large']:
            batch(key,[trials[0],trials[i]])
    choice,success=t.verdict(scores)
    info=dict(source=digest(src/'portrait.blend'),choice=choice,control=trials[choice],qualified=success,
              calibration=digest(lab/'calibration.json'))
    for key,data in summary.items():
        j=i if key.endswith('screen') else 1
        data['retained']=bool(j and t.passed(scores[key][0],scores[key][j]))
        path=lab/(key+'.json')
        if not path.exists():
            write(path,data)
        if read(path)!=data:
            raise ValueError('Conflicting measured trial')
        info[key]=digest(path)
    doc=lab/'decision.json'
    if not doc.exists():
        write(doc,info)
    if read(doc)!=info:
        raise ValueError('Unregistered tone profile')
    return info


FRAMES=('measurement','screen','print_screen','verification','large')


def check_series(plans,opt=OPT):
    from .root_band import verify
    if (plans.keys()!=set(FRAMES) or len({v['seed'] for v in plans.values()})!=len(FRAMES)
        or any(plans[k][u]!=opt[k][u] for k in FRAMES for u in ('seed','samples'))
        or plans['measurement']['resolution']!=plans['screen']['resolution']):
        raise ValueError('Missing or confounded exposures')
    verify(*(plans[k] for k in FRAMES[1:]))


def releasable(candidate,additional,whole,face):
    return bool(candidate['qualified'] and additional['passed'] and whole and face)


def remeasure(src,lab,view,opt=OPT):
    """Read every render back, solve again, and match the measured UV samples and strand array."""
    from .optical_series import check
    from .waterline import border
    from .pigment_delta import resized
    record=read(lab/'decision.json')
    calibration=read(lab/'calibration.json')
    parent=digest(src/'portrait.blend')
    i=record['choice']
    if (not 0<i<len(opt['recipes']) or record['calibration']!=digest(lab/'calibration.json')
            or calibration['source']!=parent or record['source']!=parent or calibration['settings']!=opt):
        raise ValueError('Different source or color experiment')
    ctx=data(src,view,opt)
    rect=s.footprint(view)[0]
    original=list(view['rgb'].shape[1::-1])
    exposures={}
    scores={}
    for key in FRAMES:
        if key=='measurement':
            entry=calibration
            trial=probes(src,lab,view,ctx,opt)
        else:
            doc=lab/(key+'.json')
            if digest(doc)!=record[key]:
                raise ValueError('Changed paired-frame measurements')
            entry=read(doc)
            trial=solutions if key.endswith('screen') else [solutions[0],solutions[i]]
        folder=lab/entry['folder']
        expected=entry['series'] if key=='measurement' else entry['sha']
        plan=read(folder/'plan.json')
        series=read(folder/'series.json')
        edge=opt[key].get('edge',original[1])
        resolution=[round(edge*original[0]/original[1]),edge]
        box=resized(rect,original,resolution)
        if (folder not in (lab/key,lab/key/'cpu') or not check(folder,series)
            or expected!=digest(folder/'series.json') or entry['plan']!=digest(folder/'plan.json')
            or plan['model']!=parent or plan['original']!=original or plan['rect']!=rect
            or plan['resolution']!=resolution or plan['box']!=box or plan['border']!=border(box,resolution)
            or plan['trials']!=trial or plan['method']!=digest(ROOT/'scripts/probe_sub_labial.py')):
            raise ValueError('Changed illumination or guide source in '+key)
        for image,controls in zip(series,trial,strict=True):
            row=image['geometry']
            if (row['settings']!=controls['params'] or row['hair']['sha']!=controls['groom']['sha']
                    or row['pigment']!=controls['channels']['albedo']['sha']):
                raise ValueError('Unexpected beard or albedo in Cycles image')
        exposures[key]=plan
        if key=='measurement':
            rows,estimates=regression(view,folder,opt)
            if (entry['program']!=[[v.tolist(),float(q)] for v,q in rows] or entry['estimates']!=estimates):
                raise ValueError('The observed attenuation differs from the saved fit')
            solutions=recipe(src,lab/'trials',*ctx,rows,opt)
            if solutions[i]!=record['control']:
                raise ValueError('The installed candidate differs from its recipe')
        else:
            values=t.measures(view,folder,plan)
            j=i if key.endswith('screen') else 1
            if values!=entry['measures'] or t.passed(values[0],values[j])!=entry['retained']:
                raise ValueError('Different paired color score in '+key)
            scores[key]=values
    check_series(exposures,opt)
    if t.verdict(scores)!=(i,record['qualified']):
        raise ValueError('Different two-resolution candidate')
    return record,scores


def hair_evidence(parent,record):
    from .coverage import read_hair
    trial=record['control']
    with np.load(CP/trial['groom']['file']) as z:
        checks=check_changes(*read_hair(parent,'beard'),z['p'],z['r'])
        pigment=read(parent/'params.json')['optical_scene']['filament']['beard']
        if not np.array_equal(np.load(CP/pigment['file']),z['c']):
            raise ValueError('Unmeasured pigmentation of the hair')
    return checks


def proposal(parent,folder,cfg,view):
    """Fit a compact 3D follicle region to measured Cycles responses of the existing skin and hair. Keep every position fixed, cross-check other lighting directions and two common camera scales."""
    from .pigment_delta import adopt
    lab=folder/'bench'
    if not (lab/'decision.json').is_file():
        study(parent,lab,view)
    if not read(lab/'decision.json')['choice']:
        raise t.NoEvidence('No supported decrease in measured error')
    record,_=remeasure(parent,lab,view)
    extras={}
    if record['qualified']:
        pigment.relight(parent,lab,view)
        extras['relight']=digest(lab/'relight.json')
    checks=hair_evidence(parent,record)
    material=adopt(folder,parent,'albedo',record['control'])
    change=t.handoff(parent,folder,cfg,'tuft_tone',record,extras)
    return dict(change,geometry=checks,material=material)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    lab=folder/'bench'
    frames=t.matched(parent,folder,selected()[0])
    candidate=read(lab/'decision.json')
    additional=read(lab/'relight.json') if candidate['qualified'] else dict(passed=False)
    local=t.passed(*frames)
    safe=bool(pigment.global_guard(before,after))
    return releasable(candidate,additional,local,safe),dict(frames=frames,qualified=candidate['qualified'],
                 optical=additional['passed'],local=local,face=safe)


def audit(parent,folder):
    from .analyze_photos import selected
    view=selected()[0]
    lab=folder/'bench'
    record,results=remeasure(parent,lab,view)
    change=read(folder/'changes.json')['updates']
    check=hair_evidence(parent,record)
    if (check!=change['geometry'] or record['control']['channels']['albedo']['source']!=digest(parent/'albedo.png')
            or change['screened']!=record['qualified'] or change['chosen']!=record['choice']):
        raise ValueError('Saved trial does not match the two-resolution candidate')
    t.check_transfer(parent,folder,record,'tuft_tone')
    lights=[]
    if record['qualified']:
        light=pigment.relight(parent,lab,view,run=False)
        if digest(lab/'relight.json')!=change['edit']['relight']:
            raise ValueError('Different paired light tests')
        lights=light['exposures']
    return dict(choice=record['choice'],geometry=check,illumination=len(lights),
                held=[r['held']['loss'] for r in results['large']])


def stage():
    from .native_selection import build
    return build('lower_tuft','tuft_tone',226,'occlusion',
        'lower_tuft probe_lower_tuft tuft_handoff sub_labial probe_sub_labial facial_fibres '
        'probe_facial_fibres goatee beard_cut root_pigment root_band surface_atlas anchor raster '
        'optical_series probe_relay labial_light pigment_delta mesh_audit probe_tone_studio coverage '
        'production_batches studio publish render',
        ['lower-tuft','tuft-tone','sub-labial','root-pigment','beard-cut','goatee','anchor','studio'],
        criterion,audit)


def main():
    from .native_pass import perform
    return perform('lower_tuft','tuft_tone','p226_occlusion',proposal,criterion,
                   'front face left45 right45 left90 right90 eye',t.NoEvidence)


if __name__=='__main__':
    main()
