"""Require photographic agreement and native registration for the left and right wet margins."""
import numpy as np
from . import contact_film as t,alt_stills as plates
from .common import ROOT,OUT,read,write,digest
from .journal import signature


def consensus(candidate,pilot,held):
    assets=set()
    for angles,record in [(set('R'),pilot),(set('RL'),held)]:
        if (not candidate or candidate not in record['accepted'] or
            set(record['measure'][candidate])!=angles or set(record['views'][candidate])!=angles or
            not all(v['passed'] is True for v in record['measure'][candidate].values())):
            raise ValueError('Missing or rejected eye')
        assets.update(row['asset'] for row in record['views'][candidate].values())
    if len(assets)!=1:
        raise ValueError('Different eye geometry')
    return next(iter(assets))


def other_camera(first,second,guide):
    pose=np.asarray(guide['pose'])
    expected=dict(first,camera_matrix=pose.tolist(),position_m=pose[:3,-1].tolist(),focus_m=guide['focus'])
    return plates.registered(expected,second)


def selected(folder):
    decision=read(folder/'decision.json')
    pair=[folder/(k+'.json') for k in ['pilot','held']]
    if not decision['winner'] or [digest(k) for k in pair]!=[decision['pilot'],decision['held']]:
        raise ValueError('Unconfirmed lens margin')
    label=decision['winner']
    pilot,held=map(read,pair)
    known=consensus(label,pilot,held)
    base,rig,views=t.p.discover()
    settings=held['profiles'][label]
    model,record=t.build(base,rig,label,settings)
    if record['sha']!=known or held['rig']!=digest(base/'rig.json') or settings!=pilot['profiles'][label]:
        raise ValueError('Different lens margin')
    return label,settings,model,record,views


def prepare_other(model,views):
    from .runtime import blender
    from .production_batches import on
    plan=dict(original=digest(model),right=views['R'],left=views['L'],
         worker=digest(ROOT/'scripts/probe_second_eye.py'))
    root=model.parent/('second-'+signature(None,plan,[])[:12])
    doc=root/'rig.json'
    if not doc.exists():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Second camera changed')
    saved=root/'saved.json'
    if not saved.is_file():
        with on('CPU'):
            blender('Focus on other eye '+model.parent.name,'probe_second_eye',doc,file=model,log=root/'transfer.log')
    dest=root/'portrait.blend'
    if read(saved)['sha']!=digest(dest) or read(saved)['input']!=digest(doc):
        raise ValueError('Unverified second camera')
    return dest


def partner(model,views):
    from . import production_batches as q,region_pairs,pixel_audit
    asset=prepare_other(model,views)
    guide=read(OUT/'renders/eye.json')
    config=guide['request']
    base=asset.parent/('print-'+signature(digest(asset),guide,[])[:12])
    out=base/'renders/eye.png'
    def shoot(names):
        q.plate(asset,'eye',config['long_edge'],config['samples'],config['maximum'],config['margin'],
             storage=base/'tiles',out=base/'renders')
    shoot([out])
    checked=pixel_audit.guarantee([out],shoot,base/'quality-retries',tiles=base/'tiles')
    data=read(out.with_suffix('.json'))
    pairs=region_pairs.camera('eye',base/'tiles',base/'renders')
    write(base/'edges.json',pairs)
    if (not other_camera(guide,data,views['L']) or not pairs['passed']
        or data['request']['source']!=digest(asset) or digest(out)!=data['sha256']
        or checked[out.name]['sha']!=data['sha256']):
        raise ValueError('Could not register the left eye')
    proof=dict(parent=digest(model),asset=asset.relative_to(ROOT).as_posix(),model=digest(asset),
               path=out.relative_to(ROOT).as_posix(),image=digest(out),pixels=checked[out.name],
               pairs=digest(base/'edges.json'),settings=digest(out.with_suffix('.json')))
    write(base/'receipt.json',proof)
    return proof


def reference():
    root,config,views=t.p.discover()
    file,record=t.p.build('control',root,config)
    return file,views


def control():
    model,views=reference()
    return partner(model,views)


def native(before,after,views,side):
    from .iris_flash import rgb16
    projection=views[side]
    half=np.array(t.p.OPT['extents'])
    xy=np.array(projection['center'])
    area=np.rint(np.r_[xy-half,xy+half]).astype(int).tolist()
    x,y,r,b=area
    frames=[]
    known=read(OUT/'renders/eye.json')
    for file in (before,after):
        data=read(file.with_suffix('.json'))
        if (digest(file)!=data['sha256'] or not other_camera(known,data,projection)):
            raise ValueError('Camera differs from measurement')
        frames.append(rgb16(file)[y:b,x:r].copy()*255.)
    score=t.rate(*frames,projection,side,area,1.)
    print('4K optical contact',side,score['decision'],score['protected']['delta'],score['passed'],flush=True)
    return dict(score,region=area,original=before.relative_to(ROOT).as_posix(),result=after.relative_to(ROOT).as_posix(),
                baseline=digest(before),trial=digest(after))


def print_pair(series):
    from . import close_proof as tests
    import cv2 as cv
    cv.setNumThreads(3)
    folder=t.PAGE/series
    candidate,settings,model,source,views=selected(folder)
    root,plates_record=plates.proof(model,source['sha'],['eye','reference'],model.parent)
    other_base=control()
    left=partner(model,views)
    old=OUT/'options/follicles/renders/eye.png'
    previous=read(t.PAGE.parent.parent/'follicles/proof.json')
    cfg=read(model.with_name('settings.json'))
    if (not previous['approved'] or previous['sha']!=cfg['input'] or
       digest(old)!=read(ROOT/previous['root']/'plates.json')['views']['eye']['after']):
        raise ValueError('Expected original with per-lash control')
    pair=dict(R=native(old,root/'renders/eye.png',views,'R'),
              L=native(ROOT/other_base['path'],ROOT/left['path'],views,'L'))
    photo=tests.reference(root)
    eye=tests.optic_test(root)
    outcome=dict(R=pair['R']['passed'],L=pair['L']['passed'],iris=eye['approved'],
                 portrait=photo['result']['accepted'])
    result=dict(model=model.relative_to(ROOT).as_posix(),sha=source['sha'],series=series,
             root=root.relative_to(ROOT).as_posix(),plates=digest(root/'plates.json'),
             evidence=digest(folder/'decision.json'),label=candidate,settings=settings,
             left=left,other_base=other_base,contact=pair,gates=outcome,approved=all(outcome.values()),
             photo=photo,optic=eye)
    write(root/'pair.json',result)
    write(folder/'proof.json',result)
    print('Native contact',candidate,outcome,flush=True)
    return result


def publish(series):
    proof=read(t.PAGE/series/'proof.json')
    root=ROOT/proof['root']
    if proof!=read(root/'pair.json') or proof['approved'] is not True:
        raise ValueError('Both eyes and photo exposure must be qualified')
    base=OUT/'options/canthus'
    left=proof['left']
    image=ROOT/left['path']
    extra={'renders/eye_left.png':(image,left['image']),'renders/eye_left.json':(image.with_suffix('.json'),left['settings']),
           'digital_human_left_eye.blend':(ROOT/left['asset'],left['model'])}
    plates.publish(base,ROOT/proof['model'],'digital_human_canthus.blend',root,proof)
    plates.package(base,extra,proof['approved'])
    write(t.PAGE/'proof.json',proof)
    return proof
