"""Protect the pupil against a broad secondary reflection during eye-light calibration."""
import cv2 as cv
import numpy as np
from .common import ROOT,OUT,REPORT,CP,read,digest,write
from .journal import signature

OPT=read(ROOT/'configs/pupil-registration.json')
PAGE=REPORT/'studies/iris-flash'


def project(labels,box,film,crop,pad):
    w,h=film
    x,y,r,t=crop
    a,b,c,d=box
    if (labels.shape!=(d-b,c-a) or not np.isin(labels,[0,1,2]).all()
        or labels.dtype!=np.uint8 or not (0<=x<r<=w and 0<=y<t<=h)
        or abs(h-w*.65)>.6 or pad<0):
        raise ValueError('Incorrect macro crop or skip')
    v,u=np.mgrid[y:t,x:r].astype('f')
    # Blender's projection uses sensor width for both axes of this physical lens.
    scale=OPT['sensor'][0]/w
    i=(u+.5)*scale-a-.5
    j=(v+.5-h*.5)*scale+OPT['sensor'][1]*.5-b-.5
    dst=cv.remap(labels,i,j,cv.INTER_NEAREST,borderMode=cv.BORDER_CONSTANT)
    if pad:
        kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*pad+1,)*2)
        dst=sum(k*cv.erode((dst==k).astype('u1'),kernel) for k in (1,2))
    return dst


def measure(y,labels):
    if (y.shape!=labels.shape or y.ndim!=2 or not np.isfinite(y).all()
       or y.min()<0. or y.max()>1.00001 or not np.isin(labels,[0,1,2]).all()):
        raise ValueError('Unregistered iris values')
    pigment=y[labels==1]
    pupil=y[labels==2]
    clean=lambda v:v[v<OPT['glint']]
    if (min(clean(q).size for q in (pigment,pupil))<OPT['min_per_region']
          or len(clean(pupil))<OPT['min_opaque']*len(pupil)):
        raise ValueError('Too little pupil or iris visible')
    pupil_med=float(np.median(clean(pupil)))
    annulus=float(np.median(clean(pigment)))
    return dict(pupil=pupil_med,annulus=annulus,contrast=annulus-pupil_med,
       dark=float(np.mean(pigment<OPT['dark'])),glint=float(np.mean(pupil>=OPT['glint'])),
       mist=float(np.mean(clean(pupil)>OPT['mist'])),bright=float(np.percentile(clean(pupil),80)))


def evidence():
    from .runtime import blender
    src=OUT/'digital_human.blend'
    original=read(OUT/'renders/eye.json')
    if original['request']['source']!=digest(src) or original['resolution']!=OPT['sensor']:
        raise ValueError('Unverified macro')
    spec=dict(options=OPT,model=original['request']['source'],pose={k:original[k] for k in
              ('lens_mm','camera_matrix','focus_m','eye','version')},
              worker=digest(ROOT/'scripts/probe_pupil_registration.py'),optic=digest(ROOT/'scripts/probe_glass.py'),
              refraction=digest(ROOT/'scripts/trace_reflection.py'))
    root=CP/'rehearsal/pupil'/signature(None,spec,[])[:14]
    doc=root/'spec.json'
    if not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Changed projection')
    if not (root/'record.json').exists():
        blender('Trace pupil','probe_pupil_registration',doc,file=src,log=root/'trace.log')
    receipt=read(root/'record.json')
    if receipt['spec']!=digest(doc) or digest(root/'classification.npy')!=receipt['image']:
        raise ValueError('Unregistered pupil')
    labels=np.load(root/'classification.npy')
    write(PAGE/'projection.json',dict(**receipt,folder=root.relative_to(ROOT)))
    return labels


def mask(labels,width,crop):
    return project(labels,OPT['box'],[width,round(width*.65)],crop,max(1,round(width*OPT['padding_px']/4096)))


RULE=read(ROOT/'configs/pupil-lighting.json')


def clear(base,test):
    return bool(test['glint']<=OPT['glint_bound'] and test['pupil']<=base['pupil']+OPT['intensity_bound']
            and test['contrast']>=max(base['contrast'],OPT['minimum_contrast'])
            and test['bright']<=base['bright']+OPT['max_shift']
            and test['mist']<=base['mist']+OPT['veil_increase'] and test['dark']<=base['dark'])


def sweep(exponent=RULE['exponent']):
    from scipy.stats import qmc
    from .iris_flash import OPT as source,KEY,UPPER
    ranges=RULE['ratio']
    keys=list(ranges)
    points=qmc.Sobol(len(keys)+2,scramble=True,seed=RULE['seed']).random_base2(exponent)
    def proposal(row):
        pick=lambda names,k:names[int(row[k]*len(names))]
        values=dict(zip(keys,[a+(b-a)*x for x,(a,b) in zip(row,ranges.values())]))
        return {pick(source['anchors'],-2):values['anchor'],pick(RULE['locations'],-1):values['wing'],
              'Dome':values['dome'],'Softbox':values['softbox'],'Kicker':values['kicker'],
              'Bounce':values['bounce'],UPPER:values['strip'],KEY:values['lower'],'Eyelight • 00.001':values['lamp']}
    return [proposal(x) for x in points]


def forecast():
    from . import iris_flash as m
    from .eye_meter import readout
    cv.setNumThreads(3)
    labels=evidence()
    camera,fields,lut,zones,meta=m.basis()
    c=m.OPT['meter']
    crop=mask(labels,c['size'],c['crop'])
    zones.update(well=crop==2,ring=crop==1)
    rng=np.random.default_rng(RULE['seed'])
    codes=list(fields)
    candidates=sweep()
    paths=[]
    samples={}
    n=0
    for k,i in RULE['samples'].items():
        sample=rng.choice(np.flatnonzero(zones[k].ravel()),i,replace=False)
        paths.append(np.stack([fields[key].reshape(-1,3)[sample] for key in codes],axis=-1))
        samples[k]=slice(n,n+i)
        n+=i
    channels=np.concatenate(paths)
    def predict(seq):
        weights=np.asarray([[p.get(k,float(k not in m.OPT['panels'])) for k in codes] for p in seq])
        return readout(channels,weights,lut)
    control=predict([{}])[0]
    columns='cost median peak near_black active hot sclera skin pupil mist contrast dark pupil_glint'.split()
    def assess(light):
        by_name=lambda k:light[:,samples[k]]
        iris,pupil,ring=map(by_name,['iris','well','ring'])
        med,peak=np.percentile(iris,[50,99.45],axis=1)
        active=(iris>med[:,None]+.085).mean(1)
        black=(iris<.015).mean(1)
        hot=(iris>.27).mean(1)
        sclera=np.median(by_name('sclera'),axis=1)
        skin=abs(by_name('skin')-control[None,samples['skin']]).mean(1)
        core=np.median(pupil,axis=1)
        mist=((pupil>OPT['mist'])&(pupil<OPT['glint'])).mean(1)
        contrast=np.median(ring,axis=1)-core
        dark=(ring<OPT['dark']).mean(1)
        high=(pupil>=OPT['glint']).mean(1)
        pos=lambda x:np.maximum(0.,x)
        risk=(.37*mist+1.8*pos(mist-.15)+11.*pos(.018-contrast)+7.*pos(core-.018)
            +3.*pos(high-.07)+1.04*dark+5.*pos(.006-hot))
        shape=(12.*abs(med-meta['origin']['median'])+1.11*abs(black-meta['origin']['near_black'])+
              .62*abs(peak-.53)+.68*abs(active-.065)+7.*abs(hot-.014)+1.79*skin+
              1.6*abs(sclera-.18)+17.*pos(skin-.041)+4.*pos(.42-peak)+2.*pos(peak-.74)+
              3.*pos(active-.113)+17.*pos(.0425-med)+4.*pos(black-.155))
        return np.column_stack((shape+risk,med,peak,black,active,hot,sclera,skin,core,mist,contrast,dark,high))
    block=RULE['block']
    rows=np.concatenate([assess(predict(candidates[i:i+block])) for i in range(0,len(candidates),block)])
    if not np.isfinite(rows).all():
        raise ValueError('Unstable pupil search')
    selected=[]
    for idx in np.argsort(rows[:,0]):
        lights=candidates[idx]
        angles=[k for k in m.OPT['anchors']+RULE['locations'] if k in lights]
        if any(x['directions']==angles for x in selected):
            continue
        selected.append(dict(tag='rim_%05d'%idx,levels=lights,directions=angles,estimate=dict(zip(columns,rows[idx].tolist()))))
        if len(selected)==RULE['shortlist']:
            break
    spec=dict(request=RULE,parameters=OPT,projection=digest(PAGE/'projection.json'),
           meter=digest(PAGE/'transport.json'),grid=signature(None,candidates,[]),tested=len(rows),
           baseline=dict(zip(columns,assess(control[None])[0].tolist())),shortlist=selected)
    store=camera/'pupil-forecast'/signature(None,spec,[])[:14]
    store.mkdir(parents=True,exist_ok=True)
    np.save(store/'expected.npy',rows)
    write(PAGE/'forecast.json',dict(spec,results=(store/'expected.npy').relative_to(ROOT),sha=digest(store/'expected.npy')))
    for proposal in selected:
        print(proposal['tag'],proposal['directions'],*[round(a,4) for a in proposal['estimate'].values()],flush=True)
    return spec
