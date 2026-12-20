"""Guard the original camera against profile and optical changes in high-resolution captures."""
import cv2 as cv
import numpy as np
from . import stability
from .common import ROOT,CP,OUT,digest,read,write

OPT=read(ROOT/'configs/close-proof.json')


def budget(a,b,crops):
    def by_index(run):
        obs=run['observed']
        keys={q['index']:[q['sface'],q['landmarks']] for q in obs}
        if len(keys)!=len(obs) or not set(keys).issubset(range(len(stability.OPT['probes']))):
            raise ValueError('Invalid perturbation labels')
        return keys
    u,v=by_index(a),by_index(b)
    same=sorted(u.keys()&v.keys())
    if len(same)<OPT['pair_minimum'] or set(crops)!={'left','right','whole'}:
        raise ValueError('Insufficient protected views')
    x,y=np.array([[q[k] for k in same] for q in (u,v)])
    if not np.isfinite([x,y]).all() or np.max(abs(np.r_[x,y][:,0]))>1.00001 or np.min(np.r_[x,y][:,1])<0:
        raise ValueError('Bad landmark or identity result')
    value=y-x
    mean,shift=value.mean(0)
    passes={}
    for k,q in crops.items():
        t='whole' if k=='whole' else 'eye'
        if not all(0<=q[field]<=255 for field in ('before','after','mae')):
            raise ValueError('Error out of range')
        passes[k]=(q['after']<=q['before']+OPT[t+'_error'] and q['mae']<=OPT[t+'_change'])
    return dict(pairs=len(same),ids=same,before=x.mean(0).tolist(),after=y.mean(0).tolist(),
         change=float(mean),shift=float(shift),deltas=value.tolist(),regions=passes,
         accepted=bool(mean>=-OPT['loss_sface'] and shift<=OPT['increase_landmarks'] and all(passes.values())))


def deviations(source,before,after,regions):
    if (source.shape!=before.shape or before.shape!=after.shape or source.ndim!=3 or source.shape[-1]!=3
            or 'whole' in regions):
        raise ValueError('Mismatched source')
    h,w=source.shape[:2]
    scores={}
    for key,(x,y,r,t) in dict(regions,whole=(0,0,w,h)).items():
        if not 0<=x<r<=w or not 0<=y<t<=h:
            raise ValueError('Bad sensor crop')
        a,b,c=(p[y:t,x:r].astype('f') for p in (source,before,after))
        dist=lambda u,v:float(np.abs(u-v).mean())
        scores[key]=dict(before=dist(a,b),after=dist(a,c),mae=dist(b,c))
    return scores


def reference(root):
    from .analyze_photos import selected
    photo=selected()[0]
    if read(OUT/'edit.json')['version']!=OPT['source']:
        raise ValueError('Different studio')
    source=photo['rgb']
    paths={k:p/'renders/reference.png' for k,p in zip(('before','after'),(OUT,root))}
    def image(path):
        if digest(path)!=read(path.with_suffix('.json'))['sha256']:
            raise ValueError('Unregistered shot')
        x=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        if x.dtype!=np.uint16 or x.shape[:2]!=(4096,round(source.shape[1]*4096/source.shape[0])):
            raise ValueError('Changed sensor')
        return cv.resize(x,source.shape[1::-1],interpolation=cv.INTER_AREA)[:,:,::-1].astype('f')/257.
    crops={}
    for name,ids in {'right':[33,133],'left':[362,263]}.items():
        pts=photo['pts'][ids,:2]
        x,y=pts.mean(0)
        w=np.linalg.norm(pts[0]-pts[1])
        dx=w*(.5+OPT['box_x'])
        dy=w*OPT['box_y']
        crops[name]=np.rint([x-dx,y-dy,x+dx,y+dy]).astype(int).tolist()
    errors=deviations(source,*[image(p) for p in paths.values()],crops)
    store=root/'photo'
    data=stability.compare(paths,store)
    test=budget(data['runs']['before'],data['runs']['after'],errors)
    record=dict(metrics=errors,boxes=crops,stability=digest(store/'stability.json'),
                settings=OPT,result=test)
    write(store/'check.json',record)
    print('Photo verification',test['pairs'],test['change'],test['shift'],test['accepted'],flush=True)
    return record


def clearance(doc,pilot,held):
    from .limbal_tint import OPT as config
    if (not doc['choices'] or doc['choices']!=held['accepted']
        or not set(held['trials']).issubset(pilot['accepted'][:config['confirm']])):
        raise ValueError('No verified optical change')
    label=doc['choices'][0]
    sources=[]
    for stage in [pilot,held]:
        q=stage['trials'][label]
        if not q['tests']['approved']:
            raise ValueError('Rejected optical adjustment')
        sources.append(q['exposure']['source'])
    if sources[0]!=sources[1]:
        raise ValueError('Changed the model between exposures')
    return label,sources[0]


def optic_test(root):
    from . import iris_clarity as ic,limbus as l,limbal_tint as lt,pupil_registration as pr,iris_flash as m
    from .macro_proof import OPTION
    _,classes,_=l.geometry()
    origin=read(l.PAGE/'original.json')
    proof=read(ic.PAGE/'macro.json')
    exposure=read(ROOT/proof['root']/'plates.json')
    if (not proof['approved'] or proof['plates']!=digest(ROOT/proof['root']/'plates.json')
        or exposure['views']['eye']['after']!=digest(OPTION/'renders/eye.png')
        or not origin['approved'] or origin['source']!=digest(ic.PAGE/'macro.json')
        or origin['projection']!=digest(l.PAGE/'projection.json')):
        raise ValueError('Invalid iris control')
    width=pr.OPT['sensor'][0]
    bounds=proof['bounds']
    x,y,r,t=bounds
    controls=[]
    for folder in [OUT,OPTION,root]:
        path=folder/'renders/eye.png'
        if digest(path)!=read(path.with_suffix('.json'))['sha256']:
            raise ValueError('Invalid gaze or sensor')
        controls.append(m.rgb16(path)[y:t,x:r].copy())
    a,b,c=controls
    field=m.roi(m.camera()[1],bounds)
    part=pr.mask(np.where(classes>2,0,classes).astype('u1'),width,bounds)
    r0,r1=[ic.evaluate(a,q,field,part,proof['reference'],width) for q in (a,c)]
    first,last=[lt.compare(b,q,classes,width,bounds) for q in (b,c)]
    test=lt.guard(first,last)
    macro=ic.admit(r0,r1)
    print('Macro protection',macro,'arc contrast ratio',test['relative'],'new',test['approved'],flush=True)
    return dict(control=digest(l.PAGE/'original.json'),projection=digest(l.PAGE/'projection.json'),
           macro=macro,iris=r1,baseline=first,treated=last,evidence=test,approved=bool(test['approved'] and macro))


def optic():
    from . import limbal_tint as lt,alt_stills
    cv.setNumThreads(3)
    doc=read(lt.PAGE/'decision.json')
    pages=[lt.PAGE/(k+'.json') for k in ('pilot','held')]
    if [digest(k) for k in pages]!=[doc['pilot'],doc['held']]:
        raise ValueError('Changed trial records')
    label,sha=clearance(doc,*[read(q) for q in pages])
    model,spec,stored=lt.prepare(label)
    if stored['sha']!=sha:
        raise ValueError('Invalid model')
    root,shots=alt_stills.proof(model,sha,['eye','reference'],model.parent)
    review=optic_test(root)
    match=reference(root)
    save=dict(source=digest(lt.PAGE/'decision.json'),label=label,profile=spec['profile'],
         model=model.relative_to(ROOT),sha=sha,root=root.relative_to(ROOT),plates=digest(root/'plates.json'),
         macro=review,photo=match,approved=bool(review['approved'] and match['result']['accepted']))
    write(root/'limbus.json',save)
    write(lt.PAGE/'proof.json',save)
    print('Limbal verification',label,save['approved'],flush=True)
    if save['approved']:
        alt_stills.publish(OUT/'options/limbus',model,'digital_human_limbus.blend',root,save)
    return save


def crop_front(rgb,box,size):
    if rgb.dtype!=np.uint16 or rgb.ndim!=3 or rgb.shape[-1]!=3:
        raise ValueError('Expected 16-bit colour')
    x,y,r,t=box
    w,h=size
    if (not 0<=x<r<=w or not 0<=y<t<=h or
            rgb.shape[0]<h or rgb.shape[1]!=round(w*rgb.shape[0]/h)):
        raise ValueError('Different frontal lens')
    return cv.resize(rgb,(w,h),interpolation=cv.INTER_AREA)[y:t,x:r]


def probe_hair(folder,doc,section):
    from . import hair_angles as h
    from .shaft_flow import score
    from .transport import LUMA
    with np.load(CP/doc['file']) as z:
        sites=z['points'][0,:,0]
        weights=z['w']*np.exp(-.5*((sites[:,1]-64.)/7.)**2)
        offset=z['d']
    measured={}
    boxes={}
    for view in ['reference',*h.ANGLES]:
        path=folder/'renders'/(view+'.png')
        trace=read(path.with_suffix('.json'))
        if trace['sha256']!=digest(path):
            raise ValueError('Unverified proof image')
        img=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        w,y=trace['resolution']
        if img.shape!=(y,w,3) or img.dtype!=np.uint16:
            raise ValueError('Inconsistent 4K plate')
        if view=='reference':
            size=(1280,1707)
            patch=crop_front(img,section['box'],size)
            estimate=patch[:,:,::-1].astype('f')@LUMA/65535.
            measured[view]=score(section['photo'],estimate,section['w'],section['test'],section['px'])
            boxes[view]=np.rint(
                np.asarray(section['box'])*np.tile([w/size[0],y/size[1]],2)).astype(int).tolist()
        else:
            coords=h.roots(sites,trace,(w,y))
            a,b=np.floor(coords.min(0)-82).astype(int)
            c,d=np.ceil(coords.max(0)+82).astype(int)
            if not 0<=a<c<=w or not 0<=b<d<=y:
                raise ValueError('Temple at edge of frame')
            boxes[view]=[int(k) for k in [a,b,c,d]]
            gray=cv.cvtColor(img[b:d,a:c],cv.COLOR_BGR2GRAY).astype('f')/257.
            measured[view]=h.channels(gray,coords-[a,b],offset,weights,y)
    return measured,boxes


def hair_choice():
    from . import temple_sensor as ts,hair_angles as h
    verdict=read(ts.PAGE/'verdict.json')
    if (not verdict['winner'] or verdict['reference']!=digest(h.PAGE/'verdict.json')
        or verdict['trial']!=digest(ts.PAGE/'trial.json') or verdict['held']!=digest(ts.PAGE/'repeat.json')):
        raise ValueError('No approved hair edit')
    label=verdict['winner']
    pair=[]
    for key in ('trial','repeat'):
        data=read(ts.PAGE/(key+'.json'))
        if label not in data['choices'] or data['input']!=digest(h.PAGE/(key+'.json')):
            raise ValueError('Missing profile evidence')
        exam=data['results'][label]
        if not exam['value']['approved']:
            raise ValueError('Rejected profile')
        exposure=exam['exposure']
        pair.append((exposure['model'],exposure['asset']['sha']))
    lab,spec=ts.survey()
    if pair[0]!=pair[1] or spec!=data['specification']['request'] or digest(CP/spec['file'])!=spec['digest']:
        raise ValueError('Changed hair model')
    return label,ROOT/pair[0][0],pair[0][1],spec,lab


def haircut():
    from . import hair_angles as h,temple_sensor as ts,alt_stills
    cv.setNumThreads(3)
    label,model,sha,spec,lab=hair_choice()
    root,shots=alt_stills.proof(model,sha,['reference',*h.ANGLES],model.parent)
    plan,section=h.plans(lab,spec,'repeat')
    orig,boxes=probe_hair(OUT,spec,section)
    result,focus=probe_hair(root,spec,section)
    if boxes!=focus:
        raise ValueError('Mismatched fields')
    ratios={k:ts.cost(result[k])/ts.cost(orig[k]) for k in h.ANGLES}
    enough=h.admit(orig,result) and max(ratios.values())<=ts.OPT['goal']
    photo=reference(root)
    save=dict(evidence=digest(ts.PAGE/'verdict.json'),label=label,model=model.relative_to(ROOT),sha=sha,
         root=root.relative_to(ROOT),plates=digest(root/'plates.json'),regions=boxes,before=orig,after=result,
         ratio=ratios,profile_pass=bool(enough),photo=photo,approved=bool(enough and photo['result']['accepted']))
    write(root/'groom.json',save)
    write(ts.PAGE/'proof.json',save)
    print('Profile verification',label,ratios,save['approved'],flush=True)
    if save['approved']:
        alt_stills.publish(OUT/'options/temple',model,'digital_human_temple.blend',root,save)
    return save
