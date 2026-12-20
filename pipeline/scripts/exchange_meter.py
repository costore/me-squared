"""Measure the appearance cost of a real glTF round trip on the matched face."""
from pathlib import Path
import cv2 as cv
import numpy as np
from .common import ROOT,read,write,digest
from .exchange_proof import confirm_pair


def regional(a,b,regions):
    """Images are 0–1, standard transfer RGB, with each mask in the same frame."""
    if (a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3 or
              any(not np.isfinite(v).all() or v.min()<0. or v.max()>1. for v in (a,b))):
        raise ValueError('Incompatible exposure arrays')
    def linear(x):
        return np.where(x>.04045,((x+.055)/1.055)**2.4,x/12.92)
    def grad(x):
        g=cv.cvtColor(x.astype('f'),cv.COLOR_RGB2GRAY)
        return np.abs(g-cv.GaussianBlur(g,(0,0),1.44))
    edge_a,edge_b=grad(a),grad(b)
    disparity=np.linalg.norm(cv.cvtColor(a.astype('f'),cv.COLOR_RGB2LAB)-
                             cv.cvtColor(b.astype('f'),cv.COLOR_RGB2LAB),axis=2)
    result={}
    for key,valid in regions.items():
        if valid.dtype!=bool or valid.shape!=a.shape[:2] or not np.any(valid):
            raise ValueError('Missing or misaligned control mask '+key)
        expected,got=a[valid],b[valid]
        energy_a,energy_b=edge_a[valid],edge_b[valid]
        error=expected-got
        result[key]=dict(pixels=int(valid.sum()),mae=float(np.abs(error).mean()),
             delta_e=float(disparity[valid].mean()),bias_rgb=error.mean(0,dtype='f8'),
             median_ratio=np.median((linear(expected)+.002)/(linear(got)+.002),0),
             mean_linear_ratio=(linear(expected).mean(0,dtype='f8')+.002)/(linear(got).mean(0,dtype='f8')+.002),
             edge_difference=float(np.abs(energy_a-energy_b).mean()),
             expected_detail=float(energy_a.mean()),imported_detail=float(energy_b.mean()))
    return result


def masks(camera,size):
    from .evaluate import sample_regions
    source=sample_regions(camera)
    x=np.arange(camera['rgb'].shape[1])[None]
    mid=camera['pts'][168,0]
    source['eye_R']=source['eyes']&(x<mid)
    source['eye_L']=source['eyes']&(x>=mid)
    return {k:cv.resize(m.astype('u1'),tuple(size),interpolation=cv.INTER_NEAREST)>0
                for k,m in source.items() if m.any()}


SET=read(ROOT/'configs/exchange-meter.json')


def cornea(a,b,options=SET['glint']):
    """Compare bright compact reflections in the centred macro, including their location."""
    if a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3:
        raise ValueError('Inconsistent macro')
    h,w=a.shape[:2]
    x,y,r,t=np.rint(np.tile([w,h],2)*options['roi']).astype(int)
    def points(im):
        mono=cv.cvtColor(im.astype('f'),cv.COLOR_RGB2GRAY)
        high=mono-cv.GaussianBlur(mono,(0,0),w*options['sigma'])
        roi=np.maximum(0.,high[y:t,x:r])
        n=max(1,int(round(roi.size*options['fraction'])))
        ix=np.argpartition(roi.ravel(),-n)[-n:]
        samples=roi.ravel()[ix]
        if not np.isfinite(samples).all():
            raise ValueError('Invalid corneal highlight')
        centre=np.average(np.stack(np.unravel_index(ix,roi.shape)),axis=1,weights=samples+1.e-6)
        return float(np.mean(samples)),centre
    pa,ca=points(a)
    pb,cb=points(b)
    shift=float(np.linalg.norm(ca-cb))
    error=abs(pa-pb)+min(pa,pb)*min(1.,shift/(options['align']*w))
    return dict(native_peak=pa,imported_peak=pb,shift_px=shift,cost=error)


def rank(studies,settings=SET):
    checks=settings['limits']
    trials={}
    for key,trial in studies.items():
        score=trial['scores']
        info=trial['input']
        a,b=(info['versions'][k] for k in ['native','imported'])
        missing=any(x.get(k) is None or not np.isfinite(x[k]) for x in (a,b)
                    for k in ('identity','landmarks','delta_e','silhouette','loss'))
        issues=[]
        if missing:
            issues.append('detection')
        else:
            values=dict(identity_drop=a['identity']-b['identity'],landmark_increase=b['landmarks']-a['landmarks'],
               delta_e_increase=b['delta_e']-a['delta_e'],mask_drop=a['silhouette']-b['silhouette'],
               photo_increase=b['loss']-a['loss'])
            issues.extend(k for k,v in values.items() if v>checks[k])
        for k in ('front','eye','reference'):
            v=info['global_mae'][k]
            if not np.isfinite(v) or not 0<=v<=checks['mae']:
                issues.append(k)
        if not np.isfinite(score['total']) or score['total']<0:
            raise ValueError('Invalid comparison score')
        trials[key]=dict(issues=issues,**score)
    viable=[k for k in trials if not trials[k]['issues']]
    if not viable:
        raise ValueError('No portable configuration passed visual checks '+str(trials))
    best=min(viable,key=lambda k:trials[k]['total'])
    return dict(best=best,trials=trials)


def adapt(source,info,iteration,settings=SET['feedback']):
    """Small log-reflectance steps, driven by the registered native-to-export RGB ratios."""
    from copy import deepcopy
    from .portable_optics import strand_opt
    result=deepcopy(source)
    largest=0.
    for region,(label,rate) in settings['terms'].items():
        if region not in info['regions'] or label not in source['tone']:
            continue
        ratio=np.asarray(info['regions'][region]['mean_linear_ratio'])
        if ratio.shape!=(3,) or np.any(ratio<=0.) or not np.isfinite(ratio).all():
            raise ValueError('Invalid measured reflectance ratio')
        bound=strand_opt().get(label.split(' •')[0],{}).get('bound',[1.65]*3)
        step=settings['decay']**iteration
        limit=settings['log_limit']*step
        shift=np.clip(rate*step*np.log(ratio),-limit,limit)
        value=np.asarray(source['tone'][label])
        changed=np.minimum(bound,value*np.exp(shift))
        result['tone'][label]=changed.tolist()
        largest=max(largest,float(np.max(np.abs(np.log(changed/value)))))
    return result,largest


def measure(work,camera=None):
    from .analyze_photos import selected
    if camera is None:
        camera=selected()[0]
    work=Path(work)
    doc=work/'request.json'
    spec=read(doc)
    reference=confirm_pair(work,'reference',spec['hashes'])
    fingerprint=digest(doc)
    if read(work/'native/reference.json')['transform']!='Standard':
        raise ValueError('Linear ratios require the calibrated reference camera')
    audit=read(work/'comparison.json')
    if (audit['request']!=fingerprint or audit['difference']['reference']['sha']!=reference['sha']
         or audit['proof']['sha256']!=spec['hashes']['imported']):
        raise ValueError('Round trip changed since evaluation')
    pair=[cv.imread(str(work/k/'reference.png'),-1)[:,:,::-1].astype('f')/65535.
           for k in ('native','imported')]
    zones=regional(*pair,masks(camera,reference['size']))
    macro=confirm_pair(work,'eye',spec['hashes'])
    if macro['sha']!=audit['difference']['eye']['sha']:
        raise ValueError('Stale eye macro')
    glint=cornea(*[cv.imread(str(work/k/'eye.png'),-1)[:,:,::-1].astype('f')/65535.
                   for k in ('native','imported')])
    info=dict(regions=zones,glint=glint,global_mae={k:v['mae'] for k,v in audit['difference'].items()},
         request=fingerprint,proof=digest(work/'comparison.json'),versions=audit['versions'])
    write(work/'regional.json',info)
    return info


def score(info,weights):
    """Match the editable asset first, with the photo score as a second constraint."""
    area=info['regions']
    def region(zone):
        return zone['mae']+.5*zone['edge_difference']+.002*zone['delta_e']
    active=[k for k in weights['regions'] if k in area]
    terms={'local':float(np.average([region(area[k]) for k in active],
                   weights=[weights['regions'][k] for k in active])),
           'shots':float(np.average([info['global_mae'][k] for k in weights['shots']],
                   weights=list(weights['shots'].values()))),
           'glint':info['glint']['cost'],'photo':info['versions']['imported']['loss']}
    return dict(terms=terms,total=sum(v*weights['combine'][k] for k,v in terms.items()))


if __name__=='__main__':
    import sys
    from .common import ROOT
    settings=read(ROOT/'configs/exchange-meter.json')
    for path in sys.argv[1:]:
        row=measure(path)
        print(path,score(row,settings))
