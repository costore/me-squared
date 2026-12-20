"""Check recent accepted captures under a common measurement before the studio sweep."""
from pathlib import Path
import math
import numpy as np
from .common import CP,ROOT,read,write,digest
WORK=CP/'feedback'
DEST=CP/'39_capture_review'
CHOICE=WORK/'capture_review.json'
OPT=read(ROOT/'configs/capture-review.json')


def ancestry(base,tip,window):
    active=[]
    visited=set()
    while tip and len(active)<window:
        if tip in visited or Path(tip).name!=tip or tip in ('.','..'):
            raise ValueError('Invalid capture lineage')
        visited.add(tip)
        loc=base/tip
        step=read(loc/'changes.json')
        if step['accepted'] and read(loc/'params.json').get('material',{}).get('rebaked'):
            active.append(tip)
        tip=step.get('parent')
    if not active:
        raise ValueError('No verified rebaked portrait')
    return active[::-1]


def rank(rows,opt=OPT):
    names=list(rows)
    weights=opt['weight']
    if (not names or set(weights)!=set(opt['maximum_regression']) or
        set(weights)!=set(opt['unit']) or not math.isclose(sum(weights.values()),1.,abs_tol=1.e-6)):
        raise ValueError('Inconsistent measurement weights')
    score={}
    detail={}
    for key,data in rows.items():
        if data['pairs']<opt['minimum_pairs'] or not all(math.isfinite(data[k]) for k in weights):
            raise ValueError('Missing common pose evidence')
        score[key]={k:(1.-data[k] if k in ('identity','shared') else data[k]) for k in weights}
    ideal={k:min(row[k] for row in score.values()) for k in weights}
    minimum=float('inf')
    count=0
    for key,d in score.items():
        loss=sum(d[k]*w/opt['unit'][k] for k,w in weights.items())
        blocked=[k for k in weights if d[k]>ideal[k]+opt['maximum_regression'][k]]
        gain=None if not math.isfinite(minimum) else minimum-loss
        if not blocked:
            minimum=min(minimum,loss)
        count=count+1 if gain is not None and (blocked or gain<opt['significant_gain']) else 0
        detail[key]=dict(metrics=rows[key],loss=loss,eligible=not blocked,blocked=blocked,gain=gain)
    shortlist=[k for k in names if detail[k]['eligible'] and detail[k]['loss']<=minimum+opt['equivalent']]
    if not shortlist:
        # Strongly conflicting metrics: use the smallest worst normalized
        # regression among portraits with stable identity, and report it.
        def regret(k):
            return max((score[k][v]-ideal[v])/t for v,t in opt['maximum_regression'].items())
        candidates=[k for k in names if 'identity' not in detail[k]['blocked']]
        selected=min(candidates,key=lambda k:(regret(k),detail[k]['loss']))
        method='minimax_with_identity_gate'
    else:
        selected=shortlist[-1]
        method='latest_within_tolerance'
    return dict(best=selected,detail=detail,stable_tail=count,shortlist=shortlist,method=method)


def shortlist(opt=OPT):
    trial=read(WORK/(opt['input']+'.json'))['best']
    names=ancestry(WORK,trial,opt['window'])
    if names[-1]!=trial:
        raise ValueError('Last calibration was not accepted')
    return {k:WORK/k/'matched.png' for k in names}


def measurements(paths,folder,run,verified=None):
    from . import appearance_metrics as appearance,stability
    from .feedback import verify_round
    from .analyze_photos import selected
    doc=folder/'patches/scores.json'
    tags={k:digest(v) for k,v in paths.items()}
    if run and not doc.exists():
        appearance.compare_many(paths,doc.parent)
    patch=read(doc)
    file=folder/'transforms/stability.json'
    if run:
        stability.compare(paths,file.parent)
    repeated=read(file)
    settings=repeated['spec']
    if (settings['inputs']!=tags or settings['photo']!=selected()[0]['row']['sha256'] or
          settings['settings']!=stability.OPT or patch['settings']!=appearance.OPT or
          list(tags)!=list(patch['runs']) or list(tags)!=list(repeated['runs'])):
        raise ValueError('Unregistered crop sensitivity test')
    results={}
    for k,p in paths.items():
        a=patch['runs'][k]
        b=repeated['runs'][k]
        m=verify_round(p.parent) if verified is None else verified[k]
        if a['image_sha256']!=tags[k] or b['pairs']!=len(b['observed']) or not (file.parent/(k+'.npz')).is_file():
            raise ValueError('Missing evidence for '+k)
        fractions=[abs(v['relative_error']) for v in b['ratios'].values()]
        results[k]=dict(identity=b['identity']['median'],landmark=b['landmarks']['mean_px']['median'],
                ratio=float(np.mean(fractions)),skin=m['regions']['skin']['delta_e76'],pairs=b['pairs'],
                lip=m['regions']['lips']['delta_e76'],eye=m['regions']['eyes']['delta_e76'],
                shared=a['sface_shared_landmarks'],dino=a['weighted_distance'])
    return results,dict(appearance=digest(doc),stability=digest(file),images=tags)


def review(paths,folder,run=False,opt=OPT):
    observations,evidence=measurements(paths,folder,run)
    selection=rank(observations,opt)
    return dict(initial=list(paths)[-1],**selection,evidence=evidence,configuration=opt,
                scope='One reference image. Paired perturbations measure sensitivity to registration. They do not test new camera angles.')


def validate():
    from .pipeline import files_in
    result=review(shortlist(),DEST)
    if result!=read(CHOICE):
        raise ValueError('Out-of-date capture selection')
    return files_in(CHOICE,DEST),dict(selected=result['best'],method=result['method'],
                 compared=len(result['detail']),tail=result['stable_tail'])


def stage():
    from .pipeline import step,python
    return step('capture_review',lambda:python('capture-review','capture_review'),validate,
        lambda:[CHOICE,DEST],'capture_review appearance_metrics stability analyze_photos feedback evaluate',
        extra=[ROOT/'configs'/(v+'.json') for v in ['capture-review','appearance-metrics','appearance-weights','stability']])


def main():
    decision=review(shortlist(),DEST,True)
    write(CHOICE,decision)
    for key,row in decision['detail'].items():
        print('Review',key,round(row['loss'],7),row['blocked'],flush=True)
    print('Chosen capture',decision['best'],flush=True)


if __name__=='__main__':
    main()
