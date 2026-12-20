"""Matched studio portrait trials. A fixed face, with world-space iris focus and real area lamps."""
import numpy as np
from .common import ROOT,CP,REPORT,OUT,read,write,digest

OPT=read(ROOT/'configs/editorial.json')


def focus(pos,axis,points,offset):
    axis=np.asarray(axis,'d')
    n=np.linalg.norm(axis)
    if n<1.e-6 or not np.isfinite(n):
        raise ValueError('Invalid optical axis')
    distance=float((pos-np.mean(points,0))@(axis/n)+offset*.001)
    if not .12<distance<2.:
        raise ValueError('Impossible focal plane')
    return distance


def defocus(distance,target,lens,aperture,edge,opt=OPT):
    if not all(np.isfinite(x) and x>0 for x in [distance,target,lens,aperture,edge]):
        raise ValueError('Invalid lens parameters')
    if min(distance,target)*1000<=lens:
        raise ValueError('Focus too close')
    return float(lens**2*abs(distance-target)/(aperture*distance*(target*1000-lens))
                 *edge/opt['camera']['height_mm'])


def cases(opt=OPT):
    data=[]
    for key,az,elev,mm,distance,fstop,bank,sign,hue,ambient,ev,frame in opt['trials']:
        lights=[]
        for name,(x,y,z),size,energy,rgb in opt['lights'][bank]:
            lights.append(dict(name=name,where=[sign*x,y,z],size=size,w=energy,rgb=rgb))
        data.append(dict(key=key,azimuth=az,elevation=elev,lens=mm,distance=distance,
             aperture=fstop,near='L' if az>0 else 'R',lights=lights,gradient=opt['backdrops'][hue],
             ambient=ambient,exposure=ev,glasses=frame,target=opt['camera']['target'],
             offset=opt['camera']['offset_mm']))
    return data


def iris(rgb,mask):
    if rgb.shape[:2]!=mask.shape or mask.dtype!=bool or mask.sum()<24:
        raise ValueError('No iris measurement')
    y=rgb@np.array([.2126,.7152,.0722])
    region=y[mask]
    return dict(median=float(np.median(region)),spark=float(np.percentile(region,99.5)-np.median(region)),
          clipped=float(np.mean(y>=250.)),highlight=float((region>170.).mean()),
          bright=float(np.percentile(region,98.)))

def expose(source,revision,folder,trial,settings=OPT):
    from .runtime import blender
    camera=settings['camera'].copy()
    doc=folder/'plan.json'
    spec=dict(source=digest(source),worker=digest(ROOT/'scripts/probe_editorial.py'),
              version=revision,trial=trial,subject=settings['subject'],camera=camera)
    if not doc.is_file():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Lighting calibration changed at '+str(folder))
    if not (folder/'portrait.png').is_file() or not (folder/'exposure.json').is_file():
        blender('Iris-plane portrait '+trial['key'],'probe_editorial',folder,
                file=source,log=folder/'cycles.log')
    info=read(folder/'exposure.json')
    if (info['image']!=digest(folder/'portrait.png') or info['model']!=digest(folder/'portrait.blend') or
        info['spec']!=digest(doc) or info['source']!=spec['source'] or info['spp']!=camera['preview_samples']):
        raise ValueError('Changed portrait or model')
    return info

FIT=read(ROOT/'configs/editorial-fit.json')


def eligible(data,opt=FIT):
    g=opt['guards']
    return bool(data['face_count']==1 and data['identity']>=g['min_identity']
         and data['skin_burn']<g['max_burn'] and data['edge']>g['min_space']
         and max(i['clipped'] for i in data['parts'].values())<g['max_lens'])


def terms(data,opt=FIT):
    l=opt['lamp']
    n=data['parts'][data['near']]
    spark=min(1.3,max(.0,(l['spark']-n['spark'])/l['spark']))
    excess=max((v['clipped'] for v in data['parts'].values()),default=0.)
    raw=dict(identity=1-data['identity'],exposure=abs(data['face_median']-l['median'])/155.,
             contrast=abs(data['contrast']-l['contrast'])/100.,
             cheek=abs(data['cheek_range']-l['shade_difference'])/100.,
             glare=max(0.,data['hair_glare']-l['hair_bright'])/125.,
             iris=abs(n['median']-l['pupil_aim'])/64.,catchlight=spark,
             clip=min(2.,excess*100+data['skin_burn']*50),
             blur=abs(data['far_blur']-opt['camera']['far_blur_target_px'])/12.,
             crowding=max(0.,opt['camera']['margin_target']-data['edge'])*9.)
    return {k:float(v*opt['scale'][k]) for k,v in raw.items()}


def cost(data,opt=FIT):
    return float(sum(terms(data,opt).values()))


def adjust(current,measured,amount,opt=FIT):
    import copy
    new=copy.deepcopy(current)
    crop=opt['camera']
    light=opt['lamp']
    new['distance']=float(current['distance']*(1.+amount*np.clip(
            2.*(crop['margin_target']-measured['edge']),0.,crop['max_extra_distance'])))
    blur=measured['far_blur']
    new['aperture']=float(np.clip(current['aperture']*(1.+amount*(blur/crop['far_blur_target_px']-1.)),
                                  4.2,crop['max_aperture']))
    n=measured['parts'][measured['near']]
    # Compensate lighting at the source. A high hair percentile lowers
    # strip power. A flat single-pixel catchlight narrows the window card.
    over=(measured['hair_glare']-light['hair_bright'])/95.
    glint=float(np.clip((light['spark']-n['spark'])/light['spark'],0.,1.))
    shade=float(np.clip((measured['cheek_range']-light['shade_difference'])/42.,-.63,1.1))
    exposure=float(np.clip((light['median']-measured['face_median'])/100.,-.24,.24))
    for lamp in new['lights']:
        if lamp['name']=='Edge':
            factor=np.clip(.57-1.18*over,light['rim_min'],light['rim_max'])
            lamp['size'][0]*=1.+amount*.26
        elif lamp['name']=='Bounce':
            factor=np.clip(1.+.61*shade+.54*exposure,.68,1.56)
        elif lamp['name']=='Card':
            factor=1.+.11*glint
            lamp['size']=[max(.101,v*(1.-amount*.46*glint)) for v in lamp['size']]
        else:
            factor=1.+light['key_step']*exposure
        lamp['w']=float(lamp['w']*(1.+amount*(factor-1.)))
    new['exposure']+=amount*exposure*.54
    return new


def regions(rgb,points,labels,record):
    import cv2 as cv
    h,w=labels.shape
    eye_indices={'R':[33,160,158,133,153,144],'L':[362,385,387,263,373,380]}
    results={}
    for k,ids in eye_indices.items():
        lid=points[ids,:2]
        x,y,u,v=[int(x) for x in (*lid.min(0),*lid.max(0))]
        cx,cy=record['iris'][k]['center']*np.array([w,h])
        radius=(u-x)*.205
        left,right=max(0,int(x-radius*.45)),min(w,int(u+radius*.45))
        lower,upper=max(0,int(y-radius*.86)),min(h,int(v+radius*.86))
        yy,xx=np.mgrid[lower:upper,left:right]
        area=rgb[lower:upper,left:right]
        inside=cv.fillConvexPoly(np.zeros(area.shape[:2],'uint8'),
                                np.rint(lid-[left,lower]).astype('i'),1)
        valid=(((xx-cx)**2+(yy-cy)**2)<radius**2)&(inside>0)
        results[k]=iris(area,valid)
        results[k]['support_pixels']=int(valid.sum())
    y=rgb@np.array([.2126,.7152,.0722])
    # MediaPipe's multiclass mask uses 1 for hair and 3 for facial skin.
    skin=y[labels==3]
    u,v=np.where(labels==1)
    if len(u)<200 or len(skin)<1000:
        raise ValueError('Insufficient visible forehead and hair')
    hair=y[u,v]
    fy,fx=np.where((labels==3)|(labels==1))
    gap=min(float(fx.min()/w),float(1.-(fx.max()+1)/w),float(fy.min()/h))
    shade=[]
    for k in [205,425]:
        cx,cy=np.rint(points[k,:2]).astype('i')
        r=max(2,round(h*.022))
        window=y[cy-r:cy+r+1,cx-r:cx+r+1]
        if not window.size:
            raise ValueError('Missing cheek')
        shade.append(float(np.median(window)))
    return dict(parts=results,skin_burn=float((skin>=249.).mean()),
                contrast=float(np.percentile(skin,90)-np.percentile(skin,10)),
                face_median=float(np.median(skin)),hair_glare=float(np.percentile(hair,97.5)),
                edge=gap,cheek_range=abs(shade[0]-shade[1]),cheeks=shade)


def evaluate(source,model,segmenter,recognizer,path,exposure,reference,grid):
    from .analyze_photos import mp_image,landmarks
    from . import stability
    import cv2 as cv
    rgb=cv.cvtColor(cv.imread(str(path)),cv.COLOR_BGR2RGB)
    p,angles,_,count=landmarks(rgb,model)
    category=segmenter.segment(mp_image(rgb)).category_mask.numpy_view().copy()
    observed=stability.observe(rgb,model,recognizer,grid)
    ids=sorted(set(observed[0])&set(reference[0]))
    if len(ids)<grid['minimum']:
        raise ValueError('Too few paired detections')
    values=[float(reference[1][i]@observed[1][i]) for i in ids]
    camera=exposure['camera']
    near=camera['near']
    far='R' if near=='L' else 'L'
    data=regions(rgb,p,category,camera)
    data.update(identity=float(np.median(values)),indices=ids,paired=values,angles=angles.tolist(),
            face_count=count,near=near,far_blur=camera['iris'][far]['defocus_estimate_px_4096'])
    return data

def assess(root,tests,grid=None):
    import cv2 as cv
    import json
    from . import stability
    from .analyze_photos import detector,segmenter,selected
    from .common import MODELS,_plain
    grid=stability.OPT if grid is None else grid
    src=selected()[0]
    cv.setNumThreads(3)
    rec=cv.FaceRecognizerSF.create(str(MODELS/'face_recognition_sface_2021dec.onnx'),'')
    result={}
    models=['face_landmarker.task','face_recognition_sface_2021dec.onnx','multiclass.tflite']
    weights={k:digest(MODELS/k) for k in models}
    with detector() as model,segmenter() as seg:
        ref=None
        for trial in tests:
            name=trial['key']
            folder=root/name
            photo=folder/'portrait.png'
            info=read(folder/'exposure.json')
            if (info['model']!=digest(folder/'portrait.blend') or info['image']!=digest(photo)
                    or info['spec']!=digest(folder/'plan.json') or read(folder/'plan.json')['trial']!=trial):
                raise ValueError('Different recorded exposure')
            fingerprint=dict(photo=src['row']['sha256'],render=info['image'],grid=grid,
                             exposure=digest(folder/'exposure.json'),weights=weights)
            file=folder/'readings.json'
            if file.is_file() and read(file)['source']==fingerprint:
                measurements=read(file)['observed']
            else:
                if ref is None:
                    ref=stability.observe(src['rgb'],model,rec,grid)
                measurements=evaluate(src,model,seg,rec,photo,info,ref,grid)
                write(file,dict(source=fingerprint,observed=measurements))
            record=dict(accepted=eligible(measurements),cost=cost(measurements),terms=terms(measurements),
                        metrics=digest(file),controls=FIT)
            doc=folder/'metrics.json'
            if not doc.exists():
                write(doc,record)
            if read(doc)!=json.loads(json.dumps(record,default=_plain)):
                raise ValueError('Different measured portrait settings')
            result[name]=dict(**record,reading=measurements)
            print('Measured',name,round(record['cost'],4),record['accepted'],
                    *(round(measurements[k],4) for k in ('identity','edge','face_median','hair_glare','far_blur')),
                    round(measurements['parts'][measurements['near']]['spark'],2),flush=True)
    return result

STUDY=read(ROOT/'configs/editorial-study.json')


def shortlist(trials,scores):
    picks=[]
    for side in ('L','R',None):
        names=[k for k,t in trials.items() if (t['near'] if t['glasses'] else None)==side
               and scores[k]['accepted']]
        if names:
            picks.append(min(names,key=lambda k:(scores[k]['cost'],k)))
    return picks


def accept(old,new,study=STUDY,opt=FIT):
    return bool(old['accepted'] and new['accepted'] and
          new['cost']<old['cost']-opt['tolerance'] and
          new['reading']['identity']>=old['reading']['identity']-study['max_identity_drop'])


def once(doc,record):
    if not doc.exists():
        write(doc,record)
    if read(doc)!=record:
        raise ValueError('Changed editorial record '+str(doc))
    return digest(doc)


def sweep(study=STUDY):
    source=ROOT/study['source']
    folder=ROOT/study['folder']
    rev=study['key']
    bank=cases()
    trials={t['key']:t for t in bank}
    for t in bank:
        expose(source,rev,folder/t['key'],t)
    scores=assess(folder,bank)
    shortlist_keys=shortlist(trials,scores)
    track={k:k for k in shortlist_keys}
    active=track.copy()
    if not active:
        raise RuntimeError('No usable focus plane')
    rounds=[]
    stops={}
    records={}
    def note(key,level,old,rate,selected,improves):
        trial=trials[key]
        before=scores[old] if old else None
        records[key]=once(folder/key/'changes.json',dict(
           candidate=key,level=level,previous=old,step=rate,selected=selected,
           improved=improves,before=before and before['cost'],after=scores[key]['cost'],
           settings=trial,reference=before and before['metrics'],
           observation=scores[key]['metrics'],assessment=digest(folder/key/'metrics.json'),
           staging=digest(folder/key/'plan.json'),measured=digest(folder/key/'exposure.json')))
    for k in trials:
        note(k,0,None,None,k in active,None)
    rounds.append(dict(level=0,trials=list(trials),chosen=track.copy()))
    for level in range(1,FIT['max_passes']+1):
        if not active:
            break
        batch=[]
        proposals={}
        for family,old in active.items():
            attempts={}
            proposals[family]=attempts
            for i,rate in enumerate(study['steps']):
                trial=adjust(trials[old],scores[old]['reading'],rate)
                name=f'{family}_{level:02d}{i}'
                trial['key']=name
                expose(source,rev,folder/name,trial)
                trials[name]=trial
                attempts[name]=rate
                batch.append(trial)
        scores.update(assess(folder,batch))
        for family,attempts in proposals.items():
            old=active[family]
            allowed=[k for k in attempts if accept(scores[old],scores[k],study)
                                      and accept(scores[family],scores[k],study)]
            winner=min(allowed,key=lambda k:(scores[k]['cost'],k),default=old)
            if winner==old:
                stops[family]='plateau'
                del active[family]
            else:
                track[family]=winner
                active[family]=winner
            for name,rate in attempts.items():
                note(name,level,old,rate,winner==name,name in allowed)
            print('Track',family,old,'->',winner,stops.get(family,'continue'),flush=True)
        rounds.append(dict(level=level,trials=[t['key'] for t in batch],chosen=track.copy()))
        once(folder/f'pass-{level:02d}.json',rounds[-1])
    stops.update({k:'budget' for k in active})
    rank=dict(source=digest(source),revision=rev,controls=study,fit=FIT,rounds=rounds,
              trace=records,selected=track,stop=stops)
    once(folder/'ranking.json',rank)
    return rank


if __name__=='__main__':
    print(sweep()['selected'])
