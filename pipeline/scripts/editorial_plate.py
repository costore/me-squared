"""Second exposure at real long-edge 4096. Keep all pilot shots and focus tests."""
import numpy as np
from .common import ROOT,OUT,REPORT,CP,write,read,digest
from . import editorial as e
from . import plates
from .accessory import copy_file,frame

FULL=e.STUDY['full']
DEST=OUT/'options/portrait'
INDEX=REPORT/'studies/editorial'
PLAN=ROOT/e.STUDY['folder']
PROBE=ROOT/'scripts/probe_editorial_plate.py'


def choose(r):
    source={v['key']:v for v in e.cases()}
    if not r.get('rounds') or r['rounds'][-1]['chosen']!=r['selected'] or set(r['selected'])!=set(r['stop']):
        raise ValueError('Incomplete ranking')
    result={}
    for family,k in r['selected'].items():
        if family not in source or not {k,family}.issubset(r['trace']) or not (
                  k==family or k.startswith(family+'_')) or r['stop'][family] not in ('plateau','budget'):
            raise ValueError('Unsupported choice')
        t=source[family]
        role=('left' if t['near']=='L' else 'right') if t['glasses'] else 'bare'
        if role in result:
            raise ValueError('Repeated editorial target')
        result[role]=k
    if len(result)!=3:
        raise ValueError('Not all three positions were approved')
    return result


def correspond(a,b):
    import cv2 as cv
    if (any(m.ndim!=3 or m.shape[-1]!=3 or m.dtype!=np.uint16 for m in [a,b])
          or abs(a.shape[1]/a.shape[0]-b.shape[1]/b.shape[0])>.002 or b.shape[0]<a.shape[0]*3):
        raise ValueError('Wrong camera frame')
    error=np.abs(cv.resize(b,a.shape[1::-1],interpolation=cv.INTER_AREA).astype('f')-a)/257.
    mae=float(error.mean())
    q99=float(np.percentile(error,99.))
    if mae>4. or q99>21.:
        raise ValueError('Pilot and full exposure differ '+str((mae,q99)))
    return dict(mean_code_8=mae,p99=q99)


def projection(trial,exposure,actual):
    if (actual['lights']!=len(trial['lights']) or actual['near']!=trial['near']
             or exposure['camera']['near']!=trial['near'] or actual['glasses']!=trial['glasses']
             or abs(actual['focus_mm']-actual['mm'])>.01 or abs(actual['focal_mm']-trial['lens'])>.001
             or any(actual[key]!=FULL[key] for key in ('width','height'))
             or actual['samples']!=FULL['spp']):
        raise ValueError('Changed focus or incompatible rig')
    errors={}
    for key in 'LR':
        d=np.array(exposure['camera']['iris'][key]['center'])-actual['iris'][key]
        errors[key]=float(np.linalg.norm(d*[actual['width'],actual['height']]))
    if not all(np.isfinite(v) and v<.6 for v in errors.values()):
        raise ValueError('Eye projection shifted')
    return dict(errors=errors,max_px=max(errors.values()))

def prepare(source,trial,role,ranking):
    from .runtime import blender
    from .journal import signature
    measurement=e.expose(ROOT/e.STUDY['source'],e.STUDY['key'],source,trial)
    if digest(source/'changes.json')!=ranking['trace'][trial['key']]:
        raise ValueError('The selected shot has changed')
    label='portrait_'+role
    recipe=dict(full=FULL,trial=trial,label=label,measurement=measurement,
         ranking=digest(PLAN/'ranking.json'),worker=digest(PROBE))
    folder=source/'full'/signature('exposure',recipe,[])[:20]
    e.once(folder/'plan.json',recipe)
    model=folder/(label+'.blend')
    marker=folder/'rig.json'
    if not marker.is_file():
        blender('Iris focus '+role,'probe_editorial_plate',folder,'save',file=source/'portrait.blend',
                log=folder/'focus.log')
    rig=read(marker)
    if (digest(model)!=rig['sha256'] or digest(folder/'plan.json')!=rig['source']
            or projection(trial,measurement,rig['actual'])!=rig['projection']):
        raise ValueError('Stale studio camera')
    width,height=FULL['width'],FULL['height']
    info=dict(source=rig['sha256'],view=role,maximum=FULL['side'],margin=FULL['border'],
              rig=digest(marker),worker=digest(PROBE),samples=FULL['spp'])
    tasks=plates.layout(width,height,info['maximum'],info['margin'])
    manifest=dict(request=info,resolution=[width,height],tiles=tasks)
    e.once(folder/'manifest.json',manifest)
    return folder,model,manifest


def expose(source,trial,role,ranking):
    from .runtime import blender
    folder,model,manifest=prepare(source,trial,role,ranking)
    picture=model.with_suffix('.png')
    plan=manifest['request']
    tasks=manifest['tiles']
    if not plates.fresh(picture,plan):
        pending=[t['index'] for t in tasks if not plates.fresh(folder/('%03d.png'%t['index']),dict(**plan,tile=t))]
        for i in range(0,len(pending),4):
            group=pending[i:i+4]
            blender(f'4096 {role} {group}','probe_editorial_plate',folder,*map(str,group),
                  file=model,log=folder/('shoot-%02d.log'%group[0]))
        plates.stitch(folder,picture,plan)
    return model,picture


def evaluate(source,trial,role,ranking):
    import cv2 as cv
    from . import stability
    from .analyze_photos import detector,segmenter,selected
    from .common import MODELS
    model,image=expose(source,trial,role,ranking)
    proof=frame(image,FULL['width'],FULL['height'])
    native=cv.imread(str(image),cv.IMREAD_UNCHANGED)
    pilot=cv.imread(str(source/'portrait.png'),cv.IMREAD_UNCHANGED)
    difference=correspond(pilot,native)
    small=image.parent/'resampled.png'
    reduced=cv.resize(native,pilot.shape[1::-1],interpolation=cv.INTER_AREA)
    if not small.exists():
        if not cv.imwrite(str(small),reduced):
            raise IOError(small)
    if not np.array_equal(cv.imread(str(small),cv.IMREAD_UNCHANGED),reduced):
        raise ValueError('Corrupt comparison')
    receipt=image.parent/'judgement.json'
    record=dict(source=digest(model),measurement=digest(image.with_suffix('.json')),
                frame=proof,comparison=digest(small),preview_match=difference,
                pilot=digest(source/'exposure.json'),pilot_score=digest(source/'metrics.json'))
    initial=read(source/'readings.json')['observed']
    if receipt.is_file():
        result=read(receipt)
        if result['inputs']!=record:
            raise ValueError('Changed full-size observation')
    else:
        with detector() as landmarker,segmenter() as segment:
            original=selected()[0]
            rec=cv.FaceRecognizerSF.create(str(MODELS/'face_recognition_sface_2021dec.onnx'),'')
            ref=stability.observe(original['rgb'],landmarker,rec,stability.OPT)
            data=e.evaluate(original,landmarker,segment,rec,small,
                        read(source/'exposure.json'),ref,stability.OPT)
        result=dict(inputs=record,observation=data,score=e.cost(data),terms=e.terms(data),
                eligible=e.eligible(data),identity_change=data['identity']-initial['identity'])
        write(receipt,result)
    if not result['eligible'] or result['identity_change']<-.035:
        raise ValueError('Exposure needs a fresh evaluation '+str(receipt))
    copy_file(model,DEST/model.name,record['source'])
    copy_file(image,DEST/image.name,proof['sha256'])
    write(INDEX/(role+'.json'),dict(role=role,trial=trial['key'],folder=model.parent.relative_to(ROOT),
             result=digest(receipt),inputs=record))
    print('Released',role,trial['key'],proof['width'],proof['height'],difference,
             result['observation']['identity'],result['score'],flush=True)


def run(only=None,plan_only=False):
    rank=read(PLAN/'ranking.json')
    if rank['fit']!=e.FIT or rank['controls']!=e.STUDY:
        raise ValueError('Unsupported campaign')
    queue=choose(rank)
    for role in ['right','left','bare']:
        if only and only!=role:
            continue
        source=PLAN/queue[role]
        trial=read(source/'plan.json')['trial']
        if plan_only:
            print(prepare(source,trial,role,rank)[0])
        else:
            evaluate(source,trial,role,rank)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--only',choices=['left','right','bare'])
    parser.add_argument('--rigs',action='store_true')
    args=parser.parse_args()
    run(args.only,args.rigs)
