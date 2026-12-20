"""Cross-check physical azimuth changes against axes extracted from independent beauty passes."""
from . import comb_field as cf,temple_sensor as ts,hair_angles as h
from .common import CP,ROOT,OUT,read,digest,write
from .raster import sample
import cv2 as cv
import numpy as np

OPT=cf.OPT
PAGE=cf.PAGE


def stripes(gray,xy,d,weight,height):
    if (len(gray.shape)!=2 or len(xy)!=len(d) or not np.isfinite(gray).all() or weight.min()<0.
         or not np.isfinite(weight).all()):
        raise ValueError('Invalid temple sample')
    sigma=height/4096.
    blur=lambda a,scale:cv.GaussianBlur(a,(0,0),max(.52,sigma*scale))
    z=gray.astype('f')
    bg=blur(z,10.)
    band=(blur(z,1.15)-bg)/(bg+32.)
    gx=cv.Scharr(band,cv.CV_32F,1,0)
    gy=cv.Scharr(band,cv.CV_32F,0,1)
    tensor=lambda m:sample(blur(m,5.5),xy)
    u=tensor(gx*gx-gy*gy)
    v=tensor(-2.*gx*gy)
    strength=tensor(gx*gx+gy*gy)
    angles=[]
    coherent=[]
    for a,b in zip(OPT['bins'],OPT['bins'][1:]):
        w=weight*((d>=a)&(d<b))
        power=np.sum(strength*w)
        if w.sum()<6. or power<.00001:
            raise ValueError('No image texture in sampling band')
        point=np.sum((u+1j*v)*w)/power
        angles.append(float(np.rad2deg(np.angle(point))*.5))
        coherent.append(float(abs(point)))
    theta=np.unwrap(angles,period=180.)
    return dict(angle=angles,coherence=coherent,gap=float(np.abs(np.diff(theta)).max()),span=float(np.ptp(theta)),
             bend=float(np.abs(np.diff(theta,n=2)).sum()))


def guard(kept,cost,design,prior,now):
    if not all(set(x)==set(h.ANGLES) for x in (cost,design,prior,now)):
        raise ValueError('Both side angles required')
    checks={}
    for name in h.ANGLES:
        x=design[name]
        old=prior[name]
        q=now[name]
        if not np.isfinite([cost[name],q['gap'],old['gap'],x['gap']]).all() or old['gap']<=0:
            raise ValueError('Invalid axis')
        checks[name]=dict(photo=bool(kept),contrast=bool(cost[name]<=OPT['max_cost']),
            design=bool(x['gap']<=OPT['max_angle_gap']),
            image=bool(q['gap']<(1.-OPT['min_gain'])*old['gap']))
    rating=float(np.mean([.31*cost[k]+.46*now[k]['gap']/prior[k]['gap']+.23*design[k]['gap']/OPT['max_angle_gap']
                           for k in h.ANGLES]))
    return dict(accepted=all(all(row.values()) for row in checks.values()),gates=checks,score=rating)


def optical(directory,doc,plan=None):
    with np.load(CP/doc['file']) as z:
        sites=z['points'][0,:,0]
        w=z['w']*np.exp(-.5*((sites[:,1]-64.)/7.)**2)
        d=z['d']
    observed={}
    for name in h.ANGLES:
        stamp=read(OUT/'renders'/(name+'.json'))
        if plan:
            roi=plan['cameras'][name]
            wh=roi['size']
            offset=roi['box'][:2]
        else:
            wh=stamp['resolution']
            offset=[0,0]
        coords=h.roots(sites,stamp,wh)-offset
        im=cv.imread(str(directory/(name+'.png')),cv.IMREAD_UNCHANGED)
        gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype('f')/257.
        observed[name]=stripes(gray,coords,d,w,wh[1])
    return observed


def verdict(orig,trial,motion,a,b):
    kept=h.admit(orig,trial)
    ratio={k:ts.cost(trial[k])/max(.01,ts.cost(orig[k])) for k in h.ANGLES}
    result=guard(kept,ratio,motion,a,b)
    return dict(sensor=ratio,motion=motion,recovered=b,decision=result)


def investigate(stage,all_keys,device=None):
    from . import production_batches as backend,pixel_audit
    cv.setNumThreads(2)
    root,doc=cf.prepare()
    plan,part=h.plans(root,doc,stage)
    measurements={}
    engines={}
    for k in ['original','dense',*all_keys]:
        q=h.shot(root,plan,part,k,stage,device or backend.preferred())
        folder=ROOT/q['images']
        for name,sha in q['frames'].items():
            path=folder/(name+'.png')
            if not pixel_audit.file(path)['ok'] or digest(path)!=sha:
                raise ValueError('Failed frame '+str(path))
            engines.setdefault(name,[]).append(read(path.with_suffix('.json'))['device'])
        previous=measurements.get('original',q)
        if previous['asset']['curves']['anchors']!=q['asset']['curves']['anchors']:
            raise ValueError('Root mismatch')
        q['stripes']=optical(folder,doc,plan)
        measurements[k]=q
    if any(len(set(v))!=1 for v in engines.values()):
        print('Recheck all hair captures on CPU',flush=True)
        with backend.on('CPU'):
            return investigate(stage,all_keys,'CPU')
    scores={}
    for k in all_keys:
        q=measurements[k]
        row=verdict(measurements['original']['metrics'],q['metrics'],doc['analysis'][k]['views'],
                   measurements['dense']['stripes'],q['stripes'])
        write(ROOT/q['images']/'angle.json',dict(row,files=q['frames'],control=measurements['dense']['frames']))
        scores[k]=row
        print('Relative',k,*[round(row['sensor'][j],3) for j in h.ANGLES],
              'angular',*[round(row['recovered'][j]['gap'],2) for j in h.ANGLES],
              'result',round(row['decision']['score'],3),row['decision']['accepted'],flush=True)
    chosen=sorted([k for k,row in scores.items() if row['decision']['accepted']],
           key=lambda k:scores[k]['decision']['score'])
    report=dict(input=digest(root/'motion.json'),settings=plan,measured=measurements,
             judgement=scores,choices=chosen,devices=engines)
    write(PAGE/(stage+'.json'),report)
    return report


def study():
    pilot=investigate('trial',list(OPT['profiles']))
    verify=pilot['choices'][:OPT['confirmed']]
    record=dict(input=digest(PAGE/'trial.json'),verification=None,winner=None)
    if verify:
        second=investigate('repeat',verify)
        for k in verify:
            if pilot['measured'][k]['asset']!=second['measured'][k]['asset']:
                raise ValueError('Changed scalp')
        def rank(label):
            return sum(w*stage['judgement'][label]['decision']['score'] for stage,w in zip([pilot,second],[.25,.75]))
        record.update(verification=digest(PAGE/'repeat.json'),winner=min(second['choices'],key=rank,default=None))
    write(PAGE/'decision.json',record)
    print('Fibre directions',record['winner'],flush=True)
    return record


if __name__=='__main__':
    study()
