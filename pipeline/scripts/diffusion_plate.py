"""Publish a new independent lamp variation only after multi-resolution visual validation."""
import copy
import numpy as np
from .common import ROOT,MODELS,read,write,digest
from .diffuser import REPORTS
from . import glint_review as gr,editorial_plate as ep
from .accessory import copy_file,frame


def permitted(study):
    winner=study['adopt']
    if winner is None:
        return None
    if winner not in study['finalists'] or winner in ('dark','base'):
        raise ValueError('Unqualified angle')
    angle,lamps=study['finalists'][winner]
    tests=[]
    for stage in ['fit','held','review']:
        obs=study[stage]
        row=obs[winner]
        if (angle=='dark' or row['rotation']!=angle or row['lamps']!=lamps
           or obs['base']['rotation']!='base' or obs['base']['lamps']):
            raise ValueError('Settings changed during cross-check')
        tests.append((obs['base'],row))
    if not gr.judged(tests):
        raise ValueError('Fresh sample and full-length checks required')
    return winner


def transfer(trial,lamps,updates):
    result=copy.deepcopy(trial)
    if set(lamps)!={a['name'] for a in trial['lights']} or not set(updates)<=set(lamps):
        raise ValueError('Light count changed')
    for spec in result['lights']:
        k=spec['name']
        actual=lamps[k]
        size=[x*updates.get(k,{}).get('scale',1.) for x in spec['size']]
        if (not np.isclose(spec['w'],actual['power'],atol=1e-6)
            or not np.allclose(actual['size'],size,atol=1e-6)
            or actual['nodes']!=(k in updates)):
            raise ValueError('Lamp changed after validation')
        spec['size']=size
    return result


def authentic(study):
    base=ROOT/study['path']
    if (digest(base/'rig.json')!=study['rig'] or digest(ROOT/'configs/portrait-glints.json')!=study['config_sha']
      or any(digest(ROOT/'scripts'/(k+'.py'))!=v for k,v in study['code'].items())):
        raise ValueError('Modified screening protocol')
    winner=permitted(study)
    if winner:
        for stage in ('fit','held','review'):
            for key in ('base',winner):
                folder=base/stage/key
                data=study[stage][key]
                sample=read(folder/'capture.json')
                if (read(folder/'observation.json')!=data or sample['source']!=digest(folder/'settings.json')
                    or data['capture']!=digest(folder/'capture.json') or sample['model']!=data['blend']
                    or sample['image']!=data['color'] or data['blend']!=digest(folder/'portrait.blend')
                    or data['color']!=digest(folder/'portrait.png')):
                    raise ValueError('Inconsistent screening observation')
    return base,winner


def prepare(root,case):
    from .runtime import blender
    from .journal import signature
    from .diffusion_rig import SOURCE
    scene=root/'review'/case
    observed=read(scene/'capture.json')
    cfg=read(scene/'settings.json')
    rig=read(root/'rig.json')
    index=read(ep.INDEX/'right.json')
    camera=ROOT/index['folder']
    original=read(camera/'plan.json')
    initial=read(camera/'rig.json')
    if (initial['source']!=digest(camera/'plan.json') or initial['sha256']!=digest(SOURCE)
       or rig['source']!=initial['sha256'] or cfg['reference']!=digest(root/'rig.json')
       or observed['source']!=digest(scene/'settings.json') or observed['model']!=digest(scene/'portrait.blend')
       or observed['image']!=digest(scene/'portrait.png') or cfg['name']!=case
       or (case=='dark')!=rig['pilots'][cfg['prototype']]['disable'] or cfg['disable']):
        raise ValueError('Incorrect candidate or source camera')
    old=original['measurement']
    measurement=dict(old,model=observed['model'],image=observed['image'],spec=observed['source'],
        device=observed['engine'],spp=observed['settings']['samples'],source=initial['sha256'])
    trial=transfer(original['trial'],observed['lamps'],cfg['lamps'])
    validation=dict(key=case,off=case=='dark',fixed=observed['fixed'],lamps=cfg['lamps'],
        rotation=observed['orientation'],worker=digest(ROOT/'scripts/probe_diffusion_scan.py'),
        bounds=rig['controls']['bounds'])
    label='portrait_diffused' if case!='dark' else 'dark'
    if original['full']!=ep.FULL or original['worker']!=digest(ep.PROBE):
        raise ValueError('Changed full plate')
    plan=dict(full=ep.FULL,measurement=measurement,label=label,trial=trial,worker=original['worker'],
          validation=validation,source=digest(scene/'capture.json'))
    folder=root/'delivery'/case/signature(None,plan,[])[:16]
    ep.e.once(folder/'plan.json',plan)
    meta=folder/'rig.json'
    target=folder/(label+'.blend')
    if not meta.exists():
        blender('Pack '+case,'probe_editorial_plate',folder,'save',file=scene/'portrait.blend',log=folder/'rig.log')
    details=read(meta)
    if (digest(target)!=details['sha256'] or details['source']!=digest(folder/'plan.json')
           or ep.projection(trial,measurement,details['actual'])!=details['projection']):
        raise ValueError('Camera setup changed')
    scan=folder/'sensor.json'
    if not scan.is_file():
        blender('Verify light and projection '+case,'probe_diffusion_scan',folder,
               'guide' if case=='dark' else 'geometry',file=target,log=folder/'sensor.log')
    rec=read(scan)
    if (rec['source']!=details['sha256'] or (case=='dark' and rec['guide']!=digest(folder/'guide.png'))
      or not np.allclose(rec['angle'],observed['orientation'],atol=1.e-6)):
        raise ValueError('Incorrect full-size metering')
    return target,plan,rec


def plate(target,recipe):
    from . import plates
    from .runtime import blender
    folder=target.parent
    full=recipe['full']
    w,h=full['width'],full['height']
    plan=dict(source=digest(target),view='diffused',maximum=full['side'],margin=full['border'],
             rig=digest(folder/'rig.json'),worker=recipe['worker'],samples=full['spp'])
    tiles=plates.layout(w,h,plan['maximum'],plan['margin'])
    ep.e.once(folder/'manifest.json',dict(request=plan,resolution=[w,h],tiles=tiles))
    path=target.with_suffix('.png')
    if not plates.fresh(path,plan):
        pending=[t['index'] for t in tiles if not plates.fresh(folder/('%03d.png'%t['index']),dict(**plan,tile=t))]
        for i in range(0,len(pending),4):
            tasks=pending[i:i+4]
            blender('Diffuse 4096 '+str(tasks),'probe_editorial_plate',folder,*map(str,tasks),
                file=target,log=folder/('shoot-%02d.log'%tasks[0]))
        plates.stitch(folder,path,plan)
    return path


def guard(a,b,before,after,ok,baseline,candidate):
    first=dict(zip(before['indices'],before['paired'],strict=True))
    second=dict(zip(after['indices'],after['paired'],strict=True))
    ids=sorted(set(first)&set(second))
    if len(ids)<8:
        raise ValueError('Too few matched detections')
    delta=np.array([second[i]-first[i] for i in ids])
    median,tail=float(np.median(delta)),float(np.percentile(delta,10.))
    checks=dict(ocular=gr.better(a,b),image=bool(ok),identity=median>=-.012 and tail>=-.03,
                full=candidate<=baseline+.009)
    return dict(passes=all(checks.values()),checks=checks,indices=ids,median_change=median,
           tenth_percentile=tail,full_change=candidate-baseline)


def matched(a,b):
    config=ep.FULL
    return (a['box']==b['box'] and a['geometry']==b['geometry'] and a['settings']==b['settings']
         and a['settings']==dict(width=config['width'],height=config['height'],seed=config['seed'],
          samples=config['spp']))


def compare(target,record,guide,sensor):
    from .diffusion_rig import SOURCE,luma
    import cv2 as cv
    if not matched(sensor,record):
        raise ValueError('Different eye projection')
    a,b,c,d=record['box']
    shape=(d-b,c-a)
    crop=target.parent/'meter'
    crop.mkdir(exist_ok=True,parents=True)
    inputs={}
    for k,path in [('original',SOURCE.with_suffix('.png')),('after',target.with_suffix('.png'))]:
        source=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        if source.shape!=(ep.FULL['height'],ep.FULL['width'],3) or source.dtype!=np.uint16:
            raise ValueError('Native full-frame RGB16 required')
        field=source[b:d,a:c]
        dest=crop/(k+'.png')
        if not dest.is_file():
            if not cv.imwrite(str(dest),field):
                raise IOError(dest)
        if not np.array_equal(field,cv.imread(str(dest),cv.IMREAD_UNCHANGED)):
            raise ValueError('Different full scale crop')
        inputs[k]=luma(dest,shape)
    off=luma(guide,shape)
    colors={k:gr.cast(off,guide,crop/(k+'.png'),record) for k in inputs}
    metrics={k:gr.color_gate(gr.inspect(inputs['original'],off,y,record),colors['original'],colors[k])
           for k,y in inputs.items()}
    return metrics


def full_face(target,plan,case):
    import cv2 as cv
    from . import stability
    from .analyze_photos import detector,segmenter,selected
    original=read(ep.INDEX/'right.json')
    origin=ROOT/original['folder']
    proof=origin/'judgement.json'
    if (digest(proof)!=original['result'] or original['inputs']['frame']['sha256']!=
           digest(ep.DEST/'portrait_right.png')):
        raise ValueError('Baseline plate changed')
    a=read(proof)
    preview=target.parent/'resampled.png'
    if not preview.is_file():
        shape=cv.imread(str(origin/'resampled.png'),-1).shape
        b=cv.imread(str(target.with_suffix('.png')),-1)
        image=cv.resize(b,shape[1::-1],interpolation=cv.INTER_AREA)
        if not cv.imwrite(str(preview),image):
            raise IOError(preview)
    expected=cv.resize(cv.imread(str(target.with_suffix('.png')),-1),
             cv.imread(str(origin/'resampled.png'),-1).shape[1::-1],interpolation=cv.INTER_AREA)
    if not np.array_equal(expected,cv.imread(str(preview),-1)):
        raise ValueError('Changed 4K preview')
    mode=stability.OPT
    with detector() as model,segmenter() as seg:
        src=selected()[0]
        rec=cv.FaceRecognizerSF.create(str(MODELS/'face_recognition_sface_2021dec.onnx'),'')
        ref=stability.observe(src['rgb'],model,rec,mode)
        data=ep.e.evaluate(src,model,seg,rec,preview,plan['measurement'],ref,mode)
    b=dict(score=ep.e.cost(data),eligible=ep.e.eligible(data),observation=data,
       terms=ep.e.terms(data),preview=digest(preview),source=case)
    return a,b


def next_pair(study):
    if study['adopt'] is not None:
        return {}
    fit=study['fit']
    ref=fit['base']
    ranked=[]
    for k,v in fit.items():
        if k not in study['finalists'] and gr.better(ref,v):
            worst=max(v['eyes'][q]['fourfold']/max(.00001,ref['eyes'][q]['fourfold']) for q in 'RL')
            if worst<=.9:
                ranked.append((worst,v['score'],k))
    return {k:[fit[k]['rotation'],fit[k]['lamps']] for _,_,k in sorted(ranked)[:gr.PROCESS['validate']]}


def paired_tests():
    first=REPORTS/'control.json'
    study=read(first)
    more=next_pair(study)
    if not more:
        return first
    root,_=authentic(study)
    trials=copy.deepcopy(study)
    trials['prior']=digest(first)
    trials['proposal']='Both iris footprints must reduce four-fold gradient concentration by at least 10% in fit.'
    trials['finalists'].update(more)
    new=gr.meter(root,'held',more)
    if new['base']!=study['held']['base']:
        raise ValueError('Different held reference')
    trials['held'].update(new)
    fit=study['fit']
    eligible={k:v for k,v in more.items() if gr.supported(fit['base'],fit[k],new['base'],new[k])}
    if eligible:
        final=gr.meter(root,'review',eligible)
        trials['review'].update(final)
        passed=[k for k in eligible if gr.judged([(d['base'],d[k]) for d in (fit,new,final)])]
        trials['adopt']=min(passed,key=lambda k:(new[k]['score'],k),default=None)
    path=REPORTS/'paired.json'
    write(path,trials)
    print('Bilateral shortlist',list(more),'accepted',trials['adopt'],flush=True)
    return path


def publish():
    import cv2 as cv
    decision=paired_tests()
    study=read(decision)
    root,case=authentic(study)
    if case is None:
        print('No accepted lighting variation. The original exposure is retained.')
        return
    target,plan,record=prepare(root,case)
    guide,_,sensor=prepare(root,'dark')
    if not matched(record,sensor):
        raise ValueError('Control and portrait are not aligned')
    path=plate(target,plan)
    shot=frame(path,ep.FULL['width'],ep.FULL['height'])
    sensor_id=read(path.with_suffix('.json'))
    match=ep.correspond(cv.imread(str(root/'review'/case/'portrait.png'),-1),cv.imread(str(path),-1))
    local=compare(target,record,guide.parent/'guide.png',sensor)
    a,b=full_face(target,plan,case)
    choice=guard(local['original'],local['after'],a['observation'],b['observation'],b['eligible'],a['score'],b['score'])
    summary=dict(control=digest(decision),case=case,folder=target.parent.relative_to(ROOT),
           guide=guide.parent.relative_to(ROOT),model=digest(target),render=shot,overlap=sensor_id['audit'],
           scale=match,source=digest(ep.INDEX/'right.json'),eyes=local,whole=b,accept=choice)
    verdict=target.parent/'acceptance.json'
    write(verdict,summary)
    if choice['passes']:
        copy_file(target,ep.DEST/target.name,record['source'])
        copy_file(path,ep.DEST/path.name,shot['sha256'])
    write(REPORTS/'portrait.json',dict(report=digest(verdict),**summary))
    print('4K studio verification',case,choice,'stored at',verdict)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--paired',action='store_true')
    args=parser.parse_args()
    if args.paired:
        paired_tests()
    else:
        publish()
