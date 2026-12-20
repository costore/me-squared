"""Select the released face from paired, full-frame quality checks at two resolutions."""
import os
import shutil
import numpy as np
from .common import ROOT,OUT,CP,read,write,digest
from . import capture_review as capture

OPT=read(ROOT/'configs/cross-scale.json')
WORK=CP/'feedback'
DEST=CP/'40_full_scale'
CHOICE=WORK/'cross_scale.json'


def nominate(previous,opt=OPT):
    ledger=previous['detail']
    keys=[previous['best'],previous['initial']]
    for stage in reversed(opt['milestones']):
        version=read(WORK/(stage+'.json'))['best']
        if version in ledger and ledger[version]['eligible']:
            keys.append(version)
    keep=list(dict.fromkeys(keys))[:opt['maximum']]
    return [k for k in ledger if k in keep]


def entries(data):
    by_index={}
    for key,v in data.items():
        table={q['index']:q for q in v['samples']}
        if len(v['samples'])!=len(table) or len(table)!=v['row']['pairs']:
            raise ValueError('Repeated probe index or missing measurement at '+key)
        by_index[key]=table
    return by_index


def losses(record,observations,indices,cfg=capture.OPT):
    terms=[]
    for j in indices:
        p=observations[j]
        v=dict(record,identity=p['sface'],landmark=p['landmarks'])
        value=sum((1.-v[k] if k in ('identity','shared') else v[k])*w/cfg['unit'][k]
                  for k,w in cfg['weight'].items())
        terms.append(value)
    costs=np.asarray(terms)
    if not np.all(np.isfinite(costs)):
        raise ValueError('Invalid visual objective')
    return costs


def consensus(base,native,plates,opt=OPT):
    """Use differences at matching crop indices. Detector shifts are not independent samples."""
    if list(native)!=list(plates) or base not in native:
        raise ValueError('Unmatched full-scale portraits')
    sets=[entries(q) for q in (native,plates)]
    common=sorted(set.intersection(*(set(v) for table in sets for v in table.values())))
    if len(common)<opt['minimum_common']:
        raise ValueError('Not enough common crop perturbations')
    flags=[capture.rank({k:v['row'] for k,v in src.items()})['detail'] for src in (native,plates)]
    values=[{k:losses(record['row'],control[k],common) for k,record in source.items()}
           for source,control in zip([native,plates],sets)]
    rows={}
    for key in native:
        shifts=[z[key]-z[base] for z in values]
        a,b=[float(np.median(x)) for x in shifts]
        w=opt['sensor_weight']
        blocked=[f[key]['blocked'] for f in flags]
        rows[key]=dict(sensor=a,plate=b,delta=w*a+(1.-w)*b,eligible=not any(blocked),
                  blocked=blocked,per_probe=np.stack(shifts).tolist(),lower=[int(np.sum(a<0.)) for a in shifts])
    stable=[k for k,q in rows.items() if q['eligible']]
    if stable:
        minimum=min(rows[k]['delta'] for k in stable)
        tie=[k for k in stable if rows[k]['delta']<=minimum+opt['equivalence']]
        winner=tie[-1]
        status='common_crop_rank'
    else:
        tie=[]
        winner=capture.rank({k:v['row'] for k,v in plates.items()})['best']
        status='no_common_shortlist'
    return dict(initial=base,best=winner,method=status,relative=rows,equivalent=tie,
                pairs=len(common),probes=common,sensor_weight=opt['sensor_weight'])


def inherit(source,destination):
    tmp=destination.with_suffix(destination.suffix+'.copying')
    destination.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(source,tmp)
    if digest(source)!=digest(tmp):
        raise ValueError('Source changed during plate import')
    tmp.replace(destination)


def registered(folder,key,archival=False):
    from .assembly import EDIT
    from .response_sync import verified
    scene=folder/EDIT
    manifest=folder/'edit.json'
    if not scene.is_file() or not manifest.is_file():
        return False
    meta=read(manifest)
    record=meta.get('origin',{})
    return (meta.get('version')==key and meta.get('file')==EDIT and
       any(t.startswith('ASSET_OK') for t in meta.get('verified',[])) and
       record.get('publisher')==digest(ROOT/'scripts/publish.py') and
       record.get('parent')==digest(WORK/key/'portrait.blend') and
       meta.get('sha')==digest(scene) and
       (archival or verified(meta,read(WORK/key/'params.json')['camera'])))


def cached_plate(key,expected):
    """Keep the original comparisons intact when importing a corrected exposure."""
    from .plates import fresh
    for place in (OUT/'reviews/calibrated'/key,OUT/'reviews'/key):
        if registered(place,key) and fresh(place/'renders/reference.png',expected(place)):
            return place
    return None


def sensor(key,root,run,archival=False):
    from .assembly import EDIT
    from .response_sync import aligned,make
    if archival and run:
        raise ValueError('Historical exposures cannot be rendered into current comparisons')
    from .delivery import shots,check_plate
    from .plates import request,fresh
    from .plate_queue import run as expose
    from .evaluate import evaluate
    path=root/key
    doc=path/'origin.json'
    scene=path/'scene'
    plate=path/'renders/reference.png'
    settings=next(s for _,v,s in shots() if v=='reference')
    if settings['edge']<OPT['minimum_image_edge']:
        raise ValueError('Full-scale audit needs the configured production resolution')
    def expected(place):
        return request(place/EDIT,'reference',settings['edge'],settings['samples'],
                       settings['maximum'],settings['margin'])
    if run and not doc.is_file():
        cache=cached_plate(key,expected)
        if cache is not None:
            candidate=cache/'renders/reference.png'
            check_plate(candidate,expected(cache),key)
            for original,dst in [(cache/EDIT,scene/EDIT),(cache/'edit.json',scene/'edit.json'),
                          (candidate,plate),(candidate.with_suffix('.json'),plate.with_suffix('.json'))]:
                inherit(original,dst)
            method='verified_camera_plate'
        else:
            make(WORK/key,scene,keys=('edit',))
            method='fresh_published_scene'
        write(doc,dict(source=digest(scene/EDIT),capture=digest(WORK/key/'portrait.blend'),
                 mode=method,version=key,settings=settings))
    saved=read(doc)
    if (not registered(scene,key,archival) or saved['source']!=digest(scene/EDIT) or saved['version']!=key or
          saved['capture']!=digest(WORK/key/'portrait.blend') or saved['settings']!=settings):
        raise ValueError('Different calibrated portrait at '+key)
    if run and not fresh(plate,expected(scene)):
        expose([(scene/EDIT,'reference',settings)],path/'tiles',plate.parent)
    meta=check_plate(plate,expected(scene),key)
    if not archival and not aligned(read(scene/'edit.json')['camera_response'],
                                    read(WORK/key/'params.json')['camera'],meta):
        raise ValueError('Published camera response differs from the accepted photo scene')
    proof=path/'assessment.json'
    if run and not proof.exists():
        evaluate(path,'renders/reference.png')
        write(proof,dict(frame=meta['sha256'],evaluation=digest(path/'metrics.json'),
                       visual=digest(path/'comparison.png'),proof=digest(plate.with_suffix('.json'))))
    audit=read(proof)
    metrics=read(path/'metrics.json')
    if (audit['frame']!=meta['sha256'] or audit['evaluation']!=digest(path/'metrics.json') or
        audit['visual']!=digest(path/'comparison.png') or audit['proof']!=digest(plate.with_suffix('.json'))
        or not metrics.get('render_landmarks') or metrics['render_size']!=meta['resolution']):
        raise ValueError('Unverified full-resolution evaluation at '+key)
    print('Full-frame plate',key,meta['device'],meta['resolution'],saved['mode'],flush=True)
    return plate,metrics


def packet(names,statistics,record):
    return {k:dict(row=statistics[k],samples=record['runs'][k]['observed']) for k in names}


def compare(run=False):
    first=read(capture.CHOICE)
    keys=nominate(first)
    native=read(capture.DEST/'transforms/stability.json')
    if first['evidence']['stability']!=digest(capture.DEST/'transforms/stability.json'):
        raise ValueError('Invalid pose perturbations')
    native_scores={k:first['detail'][k]['metrics'] for k in keys}
    if not keys or not all(first['evidence']['images'][k]==digest(WORK/k/'matched.png') for k in keys):
        raise ValueError('Unexpected pose finalists')
    paths={}
    statistics={}
    for key in keys:
        paths[key],statistics[key]=sensor(key,DEST,run)
    values,evidence=capture.measurements(paths,DEST,run,statistics)
    plates=read(DEST/'transforms/stability.json')
    if any(native['spec'][k]!=plates['spec'][k] for k in ('settings','photo','weights')):
        raise ValueError('Paired scales require the same source, weights and camera perturbations')
    decision=consensus(first['best'],packet(keys,native_scores,native),packet(keys,values,plates))
    return dict(**decision,order=keys,sensor=native_scores,full_resolution=values,
                evidence=evidence,prior=digest(capture.CHOICE),settings=OPT,
                scope='Sensor and full-resolution Cycles frames are compared in the calibrated pose. This is an in-sample model selection, not an independent verification of identity.')


def validate():
    from .pipeline import files_in
    outcome=compare(False)
    if read(CHOICE)!=outcome:
        raise ValueError('Capture choice differs from plate measurements')
    return files_in(CHOICE,DEST),dict(selected=outcome['best'],paired_probes=outcome['pairs'],
                                versions=outcome['order'],method=outcome['method'])


def stage():
    from .pipeline import step,python
    return step('cross_scale',lambda:python('cross-scale','cross_scale'),validate,lambda:[CHOICE,DEST],
           'cross_scale capture_review delivery plates plate_queue regions_cycles production_batches '
           'publish assembly render appearance_metrics stability analyze_photos feedback evaluate '
           'response_sync probe_response_sync',
           ['render'],[ROOT/'configs'/(f+'.json') for f in ('capture-review','cross-scale','studio',
              'delivery','plate-queue','batches','stability','appearance-metrics','appearance-weights')]
              +[ROOT/'tests/blender_asset.py',ROOT/'tests/blender_response.py'])


if __name__=='__main__':
    result=compare(True)
    write(CHOICE,result)
    for k,v in result['relative'].items():
        print('Relative loss',k,v['sensor'],v['plate'],v['delta'],v['blocked'],flush=True)
    print('Selected',result['best'],result['method'],flush=True)
