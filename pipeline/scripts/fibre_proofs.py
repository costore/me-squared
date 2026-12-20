"""Native sensor and matched photographic checks for visible shafts in the assembled portrait."""
from . import follicle_finish as ff,comb_test as test,alt_stills as archive,close_proof as checks
from .common import ROOT,OUT,CP,read,write,digest
import cv2 as cv


def entry(k,trial,held):
    if not k or k not in trial['accepted'] or k not in held['accepted']:
        raise ValueError('Insufficient observations')
    if any(not row['summary'][k]['tests']['approved'] for row in (trial,held)):
        raise ValueError('Rejected trial')
    if trial['frames'][k]['asset']!=held['frames'][k]['asset']:
        raise ValueError('Different arc geometry')
    return held['frames'][k]['asset']['sha']


def merge(gates):
    if not gates:
        raise ValueError('No camera evidence')
    return all(v is True for v in gates.values())


def setup_contact():
    data=read(ff.PAGE/'decision.json')
    cases=[ff.PAGE/(k+'.json') for k in ['pilot','held']]
    if [digest(f) for f in cases]!=[data['pilot'],data['held']]:
        raise ValueError('Changed follicle trials')
    label=data['winner']
    src=entry(label,*(read(p) for p in cases))
    model,plan,asset=ff.prepare(label)
    if not src or asset['sha']!=src:
        raise ValueError('Unexpected local tissue')
    return label,model,plan,asset


def eyelash():
    from .iris_flash import rgb16
    from . import limbus
    cv.setNumThreads(3)
    key,model,plan,asset=setup_contact()
    root,frames=archive.proof(model,asset['sha'],['eye','reference'],model.parent)
    # The 4K control differs in actual emitter visibility when there are no lashes.
    # Acquire the exact same shutter, tiles, settings, seed, and sensor as the final exposure.
    bald,_,guide=ff.prepare('bare')
    omit,raw=archive.proof(bald,guide['sha'],['eye'],bald.parent)
    base=OUT/'options/limbus'
    validate=read(limbus.PAGE/'proof.json')
    if (not validate['approved'] or validate['sha']!=plan['source']
       or digest(base/'renders/eye.png')!=read(ROOT/validate['root']/'plates.json')['views']['eye']['after']):
        raise ValueError('Different macro light')
    cfg=ff.OPT['held']
    x,y,t,u=cfg['crop']
    def load(f):
        return rgb16(f/'renders/eye.png')[y:u,x:t].copy()
    contrast=ff.compare(load(omit),load(base),load(root),cfg)
    result=ff.safe(contrast)
    view=checks.optic_test(root)
    portrait=checks.reference(root)
    gates=dict(crop=result['approved'],optic=view['approved'],whole=portrait['result']['accepted'])
    approved=merge(gates)
    record=dict(evidence=digest(ff.PAGE/'decision.json'),label=key,sha=asset['sha'],
       model=model.relative_to(ROOT),root=root.relative_to(ROOT),plates=digest(root/'plates.json'),
       bare=omit.relative_to(ROOT),bare_plates=digest(omit/'plates.json'),previous=digest(limbus.PAGE/'proof.json'),
       measure=contrast,scores=result,optic=view,photo=portrait,gates=gates,approved=approved)
    write(root/'contact.json',record)
    write(ff.PAGE/'proof.json',record)
    print('Follicle 4K',key,contrast,approved,gates,flush=True)
    if approved:
        archive.publish(OUT/'options/follicles',model,'digital_human_eyelids.blend',root,record)
    return record


def prepare_temples():
    decision=read(test.PAGE/'decision.json')
    k=decision['winner']
    if (not k or digest(test.PAGE/'trial.json')!=decision['input']
        or digest(test.PAGE/'repeat.json')!=decision['verification']):
        raise ValueError('Unconfirmed groom')
    first,last=[read(test.PAGE/(n+'.json')) for n in ('trial','repeat')]
    if (k not in first['choices'] or k not in last['choices'] or
        first['measured'][k]['asset']!=last['measured'][k]['asset']):
        raise ValueError('Inconsistent candidate curves')
    path,doc=test.cf.prepare()
    item=last['measured'][k]
    if digest(path/'motion.json')!=first['input'] or first['input']!=last['input']:
        raise ValueError('Unregistered groom')
    return k,ROOT/item['model'],item['asset']['sha'],path,doc


def temple():
    cv.setNumThreads(3)
    key,model,sha,lab,doc=prepare_temples()
    root,frames=archive.proof(model,sha,['reference',*test.h.ANGLES],model.parent)
    baseline=OUT/'options/temple'
    previous=read(test.ts.PAGE/'proof.json')
    before=read(ROOT/previous['root']/'plates.json')
    if not previous['approved'] or any(
         digest(baseline/'renders'/(k+'.png'))!=before['views'][k]['after'] for k in test.h.ANGLES):
        raise ValueError('Incorrect prior')
    setup,section=test.h.plans(lab,doc,'repeat')
    orig,boxes=checks.probe_hair(OUT,doc,section)
    revised,areas=checks.probe_hair(root,doc,section)
    if areas!=boxes:
        raise ValueError('Camera shifted')
    old,after=[test.optical(path/'renders',doc) for path in (baseline,root)]
    judgement=test.verdict(orig,revised,doc['analysis'][key]['views'],old,after)
    portrait=checks.reference(root)
    gates=dict(surface=judgement['decision']['accepted'],photo=portrait['result']['accepted'])
    approved=merge(gates)
    record=dict(evidence=digest(test.PAGE/'decision.json'),label=key,sha=sha,
       model=model.relative_to(ROOT),root=root.relative_to(ROOT),plates=digest(root/'plates.json'),
       previous=digest(test.ts.PAGE/'proof.json'),base=old,regions=boxes,before=orig,
       after=revised,measure=judgement,photo=portrait,gates=gates,approved=approved)
    write(root/'direction.json',record)
    write(test.PAGE/'proof.json',record)
    print('Groom 4K',key,judgement['sensor'],judgement['decision'],approved,flush=True)
    if approved:
        archive.publish(OUT/'options/direction',model,'digital_human_groom.blend',root,record)
    return record
