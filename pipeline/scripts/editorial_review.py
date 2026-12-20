"""Replay the light and lens search from recorded measurements and render checksums."""
from pathlib import Path
import json,os
import numpy as np
from .common import ROOT,MODELS,read,digest,write,_plain
from . import editorial as e,editorial_plate as ep,stability


def confirm(observed,stats):
    pairs=np.array(observed['paired'])
    ids=observed['indices']
    if (len(pairs)!=len(ids) or sorted(set(ids))!=ids or len(ids)<stability.OPT['minimum']
         or not np.isfinite(pairs).all() or np.abs(pairs).max()>1.00001
         or abs(np.median(pairs)-observed['identity'])>1.e-8
         or e.eligible(observed)!=stats['accepted'] or e.terms(observed)!=stats['terms']
         or abs(e.cost(observed)-stats['cost'])>1.e-10):
        raise ValueError('Measured pilot data do not match the decision')
    return True


def rects(iris,near):
    rect={'all':[0.,0.,1.,1.]}
    for label,k in zip(('near','far'),(near,'L' if near=='R' else 'R')):
        x,y=iris[k]['center']
        w=.145
        h=w*.80/1.75
        rect[label]=[x-w,y-h,x+w,y+h]
        if not all(.0<=v<=1. for v in rect[label]):
            raise ValueError('Iris crop falls outside visible image')
    rect['head']=[.14,.024,.86,.30]
    rect['lips']=[.18,.59,.82,.815]
    return rect


def ref(path,sha=None):
    p=Path(path).resolve()
    if not p.is_relative_to(ROOT) or not p.is_file():
        raise ValueError('Missing local evidence '+str(path))
    actual=digest(p)
    if sha and sha!=actual:
        raise ValueError('Changed record '+str(path))
    return dict(file=Path(os.path.relpath(p,ep.INDEX)).as_posix(),sha256=actual)


def measured(k,hashes,rank,photograph,weights):
    folder=ep.PLAN/k
    changes=ref(folder/'changes.json',hashes[k])
    update=read(folder/'changes.json')
    spec=read(folder/'plan.json')
    exposure=read(folder/'exposure.json')
    metrics=read(folder/'metrics.json')
    check=read(folder/'readings.json')
    obs=check['observed']
    shots=ref(folder/'exposure.json',update['measured'])
    evidence=ref(folder/'readings.json',update['observation'])
    controls=ref(folder/'plan.json',update['staging'])
    score=ref(folder/'metrics.json',update['assessment'])
    if (exposure['spec']!=controls['sha256'] or spec['version']!=rank['revision']
           or spec['source']!=rank['source'] or spec['source']!=exposure['source']
           or spec['worker']!=digest(ROOT/'scripts/probe_editorial.py')
           or spec['trial']!=update['settings'] or spec['trial']['key']!=k or update['candidate']!=k
           or update['after']!=metrics['cost'] or metrics['metrics']!=evidence['sha256']
           or metrics['controls']!=e.FIT or check['source']!=dict(photo=photograph,render=exposure['image'],
              grid=stability.OPT,exposure=shots['sha256'],weights=weights)):
        raise ValueError('Broken proof chain '+k)
    confirm(obs,metrics)
    camera=exposure['camera']
    return dict(key=k,round=update['level'],adopted=update['selected'],previous=update['previous'],
       trial=spec['trial'],camera=camera,reading=obs,accepted=metrics['accepted'],
       crop=rects(camera['iris'],obs['near']),cost=metrics['cost'],terms=metrics['terms'],
       files=dict(photo=ref(folder/'portrait.png',exposure['image']),blend=ref(folder/'portrait.blend',exposure['model']),
                  readings=evidence,changes=changes,settings=controls,pose=shots,score=score))


def replay(bank,rank):
    trials={t['key']:t for t in e.cases()}
    chosen={k:k for k in e.shortlist(trials,bank)}
    pending=chosen.copy()
    decisions={}
    if rank['rounds'][0]!=dict(level=0,trials=list(trials),chosen=chosen):
        raise ValueError('Inconsistent first selection')
    for key,t in trials.items():
        if t!=bank[key]['trial'] or (key in chosen)!=bank[key]['adopted'] or bank[key]['previous']:
            raise ValueError('The pilot plan changed')
    for level,r in enumerate(rank['rounds'][1:],1):
        tested=[]
        for family,previous in list(pending.items()):
            old=bank[previous]
            cases=[]
            for i,amount in enumerate(e.STUDY['steps']):
                key=f'{family}_{level:02d}{i}'
                t=e.adjust(old['trial'],old['reading'],amount)
                t['key']=key
                if bank[key]['previous']!=previous or t!=bank[key]['trial'] or bank[key]['round']!=level:
                    raise ValueError('Change is not based on previous reading')
                if e.accept(old,bank[key]) and e.accept(bank[family],bank[key]):
                    cases.append(key)
                tested.append(key)
            winner=min(cases,key=lambda k:(bank[k]['cost'],k),default=previous)
            chosen[family]=winner
            if winner==previous:
                decisions[family]='plateau'
                del pending[family]
            else:
                pending[family]=winner
        if r!=dict(level=level,trials=tested,chosen=chosen):
            raise ValueError('Changed stops or choice')
        for k in tested:
            if (k in chosen.values())!=bank[k]['adopted']:
                raise ValueError('Unverified winner '+k)
    if pending and len(rank['rounds'])!=e.FIT['max_passes']+1:
        raise ValueError('An improving track ended early')
    decisions.update({k:'budget' for k in pending})
    if rank['selected']!=chosen or rank['stop']!=decisions:
        raise ValueError('Selection differs on replay')
    return ep.choose(rank)

def release(k,role,pilot):
    from .editorial_plate import INDEX,DEST
    marker=INDEX/(role+'.json')
    if not marker.is_file():
        return None
    doc=read(marker)
    if doc['trial']!=k or doc['role']!=role:
        raise ValueError('Changed placement')
    folder=ROOT/doc['folder']
    key='portrait_'+role
    receipt=ref(folder/'judgement.json',doc['result'])
    check=read(folder/'judgement.json')
    exp=read(folder/'plan.json')
    rig=read(folder/'rig.json')
    audit=read(folder/(key+'.json'))
    link=check['inputs']
    if (link!=doc['inputs'] or rig['source']!=digest(folder/'plan.json')
             or rig['sha256']!=link['source'] or link['source']!=audit['request']['source']
             or audit['sha256']!=link['frame']['sha256'] or pilot['trial']!=exp['trial']
             or exp['measurement']!=read(ep.PLAN/k/'exposure.json')
             or exp['ranking']!=digest(ep.PLAN/'ranking.json')
             or rig['projection']!=ep.projection(exp['trial'],exp['measurement'],rig['actual'])
             or not check['eligible'] or check['identity_change']<-.035):
        raise ValueError('Changed camera proof')
    obs=check['observation']
    confirm(obs,dict(accepted=check['eligible'],cost=check['score'],terms=check['terms']))
    return dict(key=k,role=role,reading=obs,terms=check['terms'],cost=check['score'],
       pilot_error=link['preview_match'],max_shift=rig['projection']['max_px'],
       tiles=audit['tile_count'],overlap=audit['audit']['overlap_mae'],device=audit['device'],
       actual=rig['actual'],crop=rects({k:dict(center=v) for k,v in rig['actual']['iris'].items()},obs['near']),
       files=dict(photo=ref(DEST/(key+'.png'),link['frame']['sha256']),
                  blend=ref(DEST/(key+'.blend'),link['source']),readings=receipt,
                  settings=ref(folder/'plan.json'),shot=ref(folder/(key+'.json'),link['measurement']),
                  comparison=ref(folder/'resampled.png',link['comparison'])))


def build(strict=False):
    from .common import REPORT
    rank=read(ep.PLAN/'ranking.json')
    photo=read(REPORT/'photos.json')
    orig=ref(ROOT/photo['selected'][0])
    if (rank['controls']!=e.STUDY or rank['fit']!=e.FIT or digest(ROOT/e.STUDY['source'])!=rank['source']):
        raise ValueError('Changed source')
    weights={k:digest(MODELS/k) for k in ['face_landmarker.task','face_recognition_sface_2021dec.onnx',
                                                    'multiclass.tflite']}
    bank={k:measured(k,rank['trace'],rank,orig['sha256'],weights) for k in rank['trace']}
    chosen=replay(bank,rank)
    released={}
    for role,key in chosen.items():
        full=release(key,role,bank[key])
        if full:
            released[key]=full
    if strict and len(released)!=len(chosen):
        raise ValueError('Waiting for the remaining full-size portraits')
    return dict(shots=bank,selected=chosen,full=released,stops=rank['stop'],rounds=rank['rounds'],
        limits=e.FIT,original=orig,ledger=ref(ep.PLAN/'ranking.json'),config=ref(ROOT/'configs/editorial.json'),
        plan=ref(ROOT/'configs/editorial-fit.json'),source=ref(ROOT/e.STUDY['source'],rank['source']))


def publish(strict=False):
    data=build(strict)
    contents=Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    charts=json.dumps(data,ensure_ascii=False,allow_nan=False,default=_plain).replace('<',r'\u003c')
    write(ep.INDEX/'records.json',data)
    page=ep.INDEX/'index.html'
    tmp=page.with_suffix('.tmp')
    tmp.write_text(contents.replace('__READINGS__',charts),encoding='utf-8')
    tmp.replace(page)
    print('Verified',len(data['shots']),'trials.',len(data['full']),'4K cameras.',flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--complete',action='store_true')
    publish(p.parse_args().complete)
