"""Recover one orientation of the reflected environment from paired stereo eye residuals."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from . import nested_light as light
OPT=read(ROOT/'configs/nested-turn.json')


def rotation(origin,offset,opt=OPT):
    a,b=np.asarray(origin),np.asarray(offset)
    if (a.shape!=(3,) or b.shape!=(3,) or not np.isfinite([a,b]).all() or
             np.linalg.norm(b)>opt['limit_deg']):
        raise ValueError('Invalid rotation of the specular environment')
    return (a+np.deg2rad(b)).tolist()


def transfer(source,fields,radiance):
    if (source.shape!=radiance.shape or source.shape!=fields.shape[:-1] or
             np.min(radiance)<0. or not np.isfinite(radiance).all()):
        raise ValueError('Unexpected HDRI radiance')
    updated=fields.copy()
    updated[...,0]=radiance
    return source-fields[...,0]+radiance,updated


def same_camera(base,info):
    return all(base[k]==info[k] for k in ('gamma','exposure','lens','matrix','view','placement','device'))


def nominate(rows,maximum):
    def fit(row):
        return np.asarray([i['loss'] for i in row['predicted']['fit']])
    valid=[]
    base=fit(rows[0])
    for i,row in enumerate(rows[1:],1):
        ratios=fit(row)/base
        if ratios.max()<1.:
            valid.append((float(.69*ratios.mean()+.31*ratios.max()),i))
    chosen=[0]
    pending=set()
    for _,i in sorted(valid):
        if rows[i]['turn'] not in pending and len(pending)<maximum:
            chosen.append(i)
            pending.add(rows[i]['turn'])
    return chosen


def capture(parent,lab,run,opt=OPT):
    from .production_batches import on
    from .runtime import blender
    source=parent/'portrait.blend'
    common=read(lab/'linear/spec.json')
    base=read(lab/'linear/groups.json')
    if common['source']!=digest(source) or base['spec']!=digest(lab/'linear/spec.json'):
        raise ValueError('Wrong exposure source')
    origin=read(parent/'params.json')['optical_scene']['hdri']['rotation']
    rows=[]
    if opt['angles_deg'][0]!=[0,0,0] or len(opt['angles_deg'])<3:
        raise ValueError('Expected a control and at least two turns')
    for i,offset in enumerate(opt['angles_deg']):
        turn=dict(original=origin,offset=offset,rotation=rotation(origin,offset,opt))
        if not i:
            rows.append(dict(turn=turn,folder='linear',proof=digest(lab/'linear/groups.json')))
            continue
        directory=f'rotations/{i:02d}'
        dst=lab/directory
        spec=dict(common,turn=turn,script=digest(ROOT/'scripts/probe_nested_turn.py'))
        doc=dst/'spec.json'
        if run and not doc.exists():
            write(doc,spec)
        if read(doc)!=spec:
            raise ValueError('Inconsistent orientation or exposure')
        record=dst/'groups.json'
        if run and not record.is_file():
            with on(base['device']):
                blender(f'Reflection orientation {i}','probe_nested_turn','measure',dst,
                          file=source,log=dst/'cycles.log')
        ref=read(record)
        applied=read(dst/'placement.json')
        if (not same_camera(base,ref) or ref['spec']!=digest(doc) or
                applied['requested']!=turn or not np.allclose(turn['rotation'],applied['applied'],atol=1.e-7)
                or list(ref['channels'])!=list(base['channels']) or
                any(digest(dst/(k+'.exr'))!=v for k,v in ref['channels'].items())):
            raise ValueError('Mismatch across the rotated environment survey')
        rows.append(dict(turn=turn,folder=directory,proof=digest(record)))
    return rows


def component(world,ambient):
    if (world.shape!=ambient.shape or not np.isfinite([world,ambient]).all() or
          np.minimum(world-ambient,0.).mean()<-.008*world.mean()):
        raise ValueError('Cannot separate room and fill response')
    return np.maximum(world-ambient,0.)


def window(spec,large,opt=OPT):
    from .pigment_delta import resized
    from .waterline import border
    size=spec['native']
    a,b,c,d=spec['box']
    p=opt['margin']
    padded=[a-p,b-p,c+p,d+p]
    wh=[round(k*light.OPT['edge']/max(size)) for k in size] if large else size
    return dict(native=size,resolution=wh,border=border(resized(padded,size,wh),wh))


def qualify(rows):
    def rank(i):
        ratios=[b['loss']/a['loss'] for g in ('fit','held') for a,b in zip(rows[0][g],rows[i][g],strict=True)]
        return .53*max(ratios)+.47*np.mean(ratios)
    valid=[i for i,v in enumerate(rows[1:],1) if light.eligible(rows[0],v)]
    return min(valid,key=rank,default=None)


def project(parent,lab,view,poses,opt=OPT):
    from scipy.ndimage import gaussian_filter
    from .incident_layers import pixels
    from .irradiance import display
    names,base,reference,camera,record=light.matrix(parent,lab,view)
    ctx=light.context(lab,view)
    goal,masks,columns=ctx
    support=light.weights(masks,columns['fit'])
    roomless=pixels(lab/'environment/Room.exr')
    rows=[]
    for j,row in enumerate(poses):
        main=base
        fields=reference
        if j:
            moved=component(pixels(lab/row['folder']/'Room.exr'),roomless)
            main,fields=transfer(base,reference,gaussian_filter(moved,(.47,.47,0.)))
        for space,prior in [('initial',None),*opt['optical']]:
            x,stats=(light.invert(goal,main,fields,support,*camera,prior,space=space)
                     if prior else (np.zeros(len(names)+2),{}))
            for fraction in (opt['steps'] if prior else [0.]):
                power=light.gains(names,x,fraction)
                predicted=display(main+np.einsum('...k,k->...',fields,x*fraction),*camera)[0]
                result=light.score(ctx,predicted)
                rows.append(dict(turn=j,index=len(rows),trial=dict(power,turn=row['turn']),
                         prior=prior,space=space,stats=stats,fraction=fraction,predicted=result))
    indices=nominate(rows,opt['screen_limit'])
    return dict(source=digest(parent/'portrait.blend'),id_map=digest(lab/'parts.png'),options=opt,
                calibration=record,poses=poses,rows=rows,indices=indices)


def probe(src,lab,view,stage,trials,run=False):
    from .runtime import blender
    from .optical_series import check
    from .production_batches import on
    from .feedback import load_rgb
    base=lab/stage
    recipe=read(lab/'linear/spec.json')
    if stage not in ('screen','confirm','large'):
        raise ValueError('Unexpected optical study step')
    info=window(dict(native=recipe['size'],box=recipe['box']),stage=='large')
    plan=dict(info,seed=light.OPT['seed']+dict(screen=147,confirm=408,large=596)[stage],
              motion=False,model=digest(src/'portrait.blend'),trials=trials,samples=light.OPT[stage],
              code=digest(ROOT/'scripts/probe_nested_turn.py'),illumination=digest(ROOT/'scripts/probe_nested_light.py'))
    doc=base/'plan.json'
    if run and not doc.exists():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Lighting or lens settings have changed')
    proof=base/'series.json'
    if run and not proof.exists():
        with on('CPU'):
            blender('Directional eye returns '+stage,'probe_nested_turn','study',base,
                    file=src/'portrait.blend',log=base/'cycles.log')
    sample=read(proof)
    if not check(base,sample):
        raise ValueError('Unmatched illumination samples')
    ctx=light.context(lab,view)
    a,b,c,d=recipe['box']
    scores=[]
    for j,(item,trial) in enumerate(zip(sample,trials,strict=True)):
        shape=item['geometry']
        if (shape['orientation']['requested']!=trial['turn'] or shape['spectra']!=len(trial['power']) or
               shape['drift']>5.e-6 or not shape['fixed'] or
               not np.allclose(shape['orientation']['applied'],trial['turn']['rotation'],atol=1.e-6)):
            raise ValueError('Unregistered camera or source changes')
        image=load_rgb(base/f'{j:03d}.png',tuple(recipe['size']))[b:d,a:c]
        scores.append(light.score(ctx,image))
    choice=qualify(scores)
    summary=dict(choice=choice,series=digest(proof),scores=scores)
    path=lab/(stage+'.json')
    if run and not path.exists():
        write(path,summary)
    if read(path)!=summary:
        raise ValueError('Illumination test history differs from remeasurement')
    return summary


def study(src,lab,view,run=False,opt=OPT):
    if run:
        light.calibrate(src,lab,view)
    reference=read(lab/'registration.json')
    if reference!=dict(model=digest(src/'portrait.blend'),parts=digest(lab/'parts.png'),
                       script=digest(ROOT/'scripts/probe_ocular.py')):
        raise ValueError('Missing the measured transmitted eye map')
    poses=capture(src,lab,run,opt)
    estimate=lab/'projection.json'
    if not run or not estimate.exists():
        proposal=project(src,lab,view,poses,opt)
        if run:
            write(estimate,proposal)
        else:
            stored=read(estimate)
            if (any(proposal[k]!=stored[k] for k in ('source','id_map','options','calibration','poses','indices'))
                  or not np.allclose([r['fraction'] for r in stored['rows']],[r['fraction'] for r in proposal['rows']])):
                raise ValueError('Changed predicted candidates')
            for row,expected in zip(stored['rows'],proposal['rows'],strict=True):
                first,second=row['trial'],expected['trial']
                if (first['turn']!=second['turn'] or first['params']!=second['params']
                       or list(first['power'])!=list(second['power'])
                       or not np.allclose([first['environment'],first['fill']],[second['environment'],second['fill']])
                       or not np.allclose(list(first['power'].values()),list(second['power'].values()))):
                    raise ValueError('Different fitted source array')
    config=read(estimate)
    rows=[config['rows'][i] for i in config['indices']]
    experiments=[r['trial'] for r in rows]
    if config['poses']!=poses or config['source']!=digest(src/'portrait.blend') or config['options']!=opt:
        raise ValueError('Changed camera-response study')
    choice=None
    checks={}
    if len(experiments)>1:
        screen=probe(src,lab,view,'screen',experiments,run)
        checks['screen']=digest(lab/'screen.json')
        choice=screen['choice']
    accepted=False
    if choice:
        trials=[experiments[k] for k in (0,choice)]
        for label in ('confirm','large'):
            result=probe(src,lab,view,label,trials,run)
            checks[label]=digest(lab/(label+'.json'))
            if result['choice']!=1:
                break
        else:
            accepted=True
    final=dict(source=config['source'],projection=digest(estimate),screened=config['indices'],
               index=choice,trial=experiments[choice] if choice else None,checks=checks,passed=accepted)
    doc=lab/'decision.json'
    if run and not doc.exists():
        write(doc,final)
    if final!=read(doc):
        raise ValueError('Recomputed lighting decision differs')
    print('Environment rotations',len(poses),'paired sensor tests',len(experiments),'choice',choice,
          'checks',list(checks),'passed',accepted,flush=True)
    return final


def inspection(result):
    if result['index'] is not None:
        if not 0<result['index']<len(result['screened']):
            raise ValueError('Invalid light candidate')
        return result['index']
    if result['passed']:
        raise ValueError('Cannot accept an unmeasured trial')
    if len(result['screened'])<2:
        raise light.Unavailable('No pose improved both calibration masks')
    # Keep the best training proposal even when none of the independent checks
    # succeeded. It gets a Blender file, full comparison and an explicit rejection.
    return 1


def full_frame(approved,before,after,dino):
    g=light.OPT['global']
    def delta(name):
        return after['regions'][name]['delta_e76']-before['regions'][name]['delta_e76']
    return bool(approved and dino<=g['dino'] and after['identity_cosine'] is not None
        and after['identity_cosine']>=before['identity_cosine']-g['identity']
        and after['render_landmarks']['mean_px']<=before['render_landmarks']['mean_px']+g['landmarks']
        and delta('skin')<=g['delta'] and delta('eyes')<=-g['eyes'])


def specimen(lab,decision):
    chosen=inspection(decision)
    plan=read(lab/'screen/plan.json')
    case=plan['trials'][chosen]
    row=read(lab/'projection.json')['rows'][decision['screened'][chosen]]
    if case!=row['trial'] or decision['index'] and decision['trial']!=case:
        raise ValueError('Unverified control exposure')
    return case


def proposal(parent,folder,cfg,view):
    """Resolve a single environment and real lamp powers from additive Cycles passes. Keep the best training control for review even if the reserved pupil, iris, sclera or eye surround rejects it."""
    if not (view.get('ann',{}).get('iris') and view['ann'].get('eyelids') and
           cfg.get('optical_scene',{}).get('hdri') and (parent/'optics.npz').is_file()):
        raise light.Unavailable('Missing physical optical rig')
    lab=folder/'bench'
    decision=study(parent,lab,view,True)
    trial=specimen(lab,decision)
    settings=cfg['optical_scene']['hdri']
    settings['rotation']=trial['turn']['rotation']
    settings['strength']*=trial['environment']
    settings['return']*=trial['fill']
    cfg['native']=dict(nested_turn=dict(guides=digest(folder/'optics.npz'),trial=trial,motion=False))
    return dict(source=parent.name,passed=decision['passed'],inspection=inspection(decision),
        evidence=digest(lab/'decision.json'),environment_degrees=trial['turn']['offset'],
        calibrated_panels=len(trial['power']),scope='Only the reference lighting is estimated. No eye is edited.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .complexion import consistency
    lab=folder/'bench'
    decision=read(lab/'decision.json')
    info=read(folder/'changes.json')['updates']
    if (info['evidence']!=digest(lab/'decision.json') or info['inspection']!=inspection(decision)
        or info['passed']!=decision['passed'] or decision['source']!=digest(parent/'portrait.blend')):
        raise ValueError('Changed evidence behind the full exposure')
    x,y,c,d=read(lab/'linear/spec.json')['box']
    ctx=light.context(lab,selected()[0])
    measures=[light.score(ctx,load_rgb(item/'matched.png')[y:d,x:c]) for item in (parent,folder)]
    similar=consistency(parent,folder,before,after,['eyes','glasses','skin','head'])
    ratio=float(similar['dino'][1]/similar['dino'][0])
    passed=full_frame(decision['passed'] and light.eligible(*measures),before,after,ratio)
    return passed,dict(registered=decision['passed'],dino_ratio=ratio,regions=measures,accepted=passed)


def audit(parent,folder):
    from .analyze_photos import selected
    lab=folder/'bench'
    record=study(parent,lab,selected()[0])
    chosen=specimen(lab,record)
    stats=read(folder/'prepared.json')['statistics']
    if (chosen!=read(folder/'params.json')['native']['nested_turn']['trial']
          or chosen['turn']!=stats['orientation']['requested'] or stats['drift']>5.e-6
          or stats['spectra']!=len(chosen['power']) or not stats['fixed']
          or not np.allclose(stats['orientation']['applied'],chosen['turn']['rotation'])):
        raise ValueError('Lighting in the saved portrait differs from the trial')
    return dict(paired_frames=len(record['screened']),selected_screen=inspection(record),
        exposure_checks=list(record['checks']),permitted=record['passed'])


def stage():
    from .native_selection import build
    return build('vestibule','nested_turn',221,'nested',
        'nested_light probe_nested_light probe_relay relay probe_emitter_balance emitter_balance '
        'probe_ocular reflected_eye incident_layers irradiance pigment_delta lash_arc complexion '
        'optical_series appearance_metrics probe_glass trace_reflection',
        ['nested-turn','nested-light','emitter-balance','incident-layers'],criterion,audit)


def main():
    from .native_pass import perform
    return perform('vestibule','nested_turn','p221_nested',proposal,criterion,
                   'front left45 right45 left90 right90 face eye',light.Unavailable)


if __name__=='__main__':
    main()
