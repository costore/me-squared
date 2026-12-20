"""Read the actual photo camera, from the same file used for all the lights."""
from .common import ROOT,OUT,REPORT,read,write,digest
from .journal import signature
import numpy as np

OPT=read(ROOT/'configs/folio-review.json')


def review(control,trial):
    thresholds=OPT['increase']
    if (set(control)!=set(thresholds) or set(trial)!=set(thresholds) or
         not np.isfinite([*control.values(),*trial.values()]).all()):
        raise ValueError('Unverified comparison')
    delta={k:(trial[k]-v)*(-1 if k in OPT['higher'] else 1) for k,v in control.items()}
    tests={k:delta[k]<=thresholds[k] for k in thresholds}
    return dict(changes=delta,tests=tests,qualified=all(tests.values()))


def collect(metrics,learned,repeated):
    if metrics['detection_count']!=1 or len(repeated['observed'])!=OPT['resamples']:
        raise ValueError('Missing perturbations')
    return dict(identity=metrics['identity_cosine'],shared=learned['sface_shared_landmarks'],
               points=metrics['render_landmarks']['mean_px'],loss=metrics['loss'],
               mask=metrics['head_silhouette_iou'],balanced=learned['weighted_distance'],
               median=repeated['landmarks']['mean_px']['median'],repeat=repeated['identity']['median'],
               **{k:metrics['regions'][k]['delta_e76'] for k in ('skin','eyes','nose','lips')})


def compare(plates,target):
    from . import evaluate,stability,appearance_metrics as learned
    from .analyze_photos import selected
    from .production_batches import on
    import cv2 as cv
    cv.setNumThreads(3)
    source=selected()[0]
    inputs={k:digest(path) for k,path in plates.items()}
    plan=dict(photo=source['row']['sha256'],images=inputs,methods=[digest(x.__file__) for x in
        [evaluate,stability,learned]],scores=digest(__file__),criteria=OPT,
        features=learned.OPT,stability=stability.OPT)
    root=target/signature(None,plan,[])[:14]
    spec=root/'exposure.json'
    if not spec.is_file():
        write(spec,plan)
    if read(spec)!=plan:
        raise ValueError('Inconsistent results folder')
    metrics={}
    shape=None
    for key,path in plates.items():
        folder=root/key
        folder.mkdir(exist_ok=True,parents=True)
        if not (folder/'metrics.json').is_file() or not (folder/'comparison.png').is_file():
            evaluate.evaluate(folder,str(path.resolve()),source)
        row=read(folder/'metrics.json')
        if (row['analysis_size']!=list(source['rgb'].shape[1::-1]) or
               (shape and shape!=row['render_size'])):
            raise ValueError('Different image dimensions')
        shape=row['render_size']
        metrics[key]=row
    with on('CPU'):
        repeat=stability.compare(plates,root/'repeat')
        scorefile=root/'features/scores.json'
        if not scorefile.is_file():
            learned.compare_many(plates,root/'features',device='CPU')
        reps=read(scorefile)
    values={}
    for key,path in plates.items():
        item=reps['runs'][key]
        if item['image_sha256']!=digest(path) or repeat['spec']['inputs'][key]!=item['image_sha256']:
            raise ValueError('Frame changed during study')
        values[key]=collect(metrics[key],item,repeat['runs'][key])
    judge={k:review(values['control'],v) for k,v in values.items() if k!='control'}
    summary=dict(recipe=digest(spec),directory=root.relative_to(ROOT).as_posix(),observations=values,
       evidence={k:digest(root/k) for k in ['features/scores.json','repeat/stability.json',
          *(k+'/'+n for k in plates for n in ['metrics.json','comparison.png'])]},
       inputs=inputs,checks=judge,calibration=OPT,dimensions=shape)
    write(root/'ratings.json',summary)
    return summary


def assess(root,camera='match'):
    from . import plates,region_pairs
    from .portrait_folio import PAGE
    model=root.parent/'portrait.blend'
    key=read(root.parent/'assembly.json')['label']
    path=root/'renders'/(camera+'.png')
    proof=read(root.parent/'sealed.json')
    doc=read(path.with_suffix('.json'))
    match=OUT/'renders/reference.png'
    old=read(match.with_suffix('.json'))
    if (digest(model)!=proof['asset'] or doc['request']['source']!=proof['asset']
       or not plates.fresh(path,doc['request']) or not region_pairs.camera(camera,root/'tiles',root/'renders')['passed']
       or digest(match)!=old['sha256'] or doc['request']['kind']!='native'
       or doc['request']['proof']!=proof['shots'][camera]
       or any(doc[k]!=old[k] for k in ('resolution','camera_matrix','lens_mm','transform','gamma','exposure','samples'))):
        raise ValueError('Different viewpoint, lights or print')
    data=compare(dict(control=match,alternative=path),root/'evaluation')
    proof=dict(print=digest(path.with_suffix('.json')),source=proof['asset'],experiment=data)
    write(PAGE/key/'photo.json',proof)
    print(data['observations'],data['checks']['alternative']['qualified'],flush=True)
    return proof
