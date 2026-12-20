"""Blend a synthetic bump using the existing anatomical pore mask and a bounded response."""
import numpy as np
from .common import ROOT,CP,TEX,OUT,read,write,digest
from .journal import signature
from . import skin_swatches as s

PAGE=s.d.PAGE/'bounded'
OPT=read(ROOT/'configs/dermal-limit.json')


def soft_knee(region,threshold,power):
    if (not np.isfinite(region).all() or np.any(region<0.) or np.any(region>1.) or
          not .1<=threshold<1. or not 1<=power<=10):
        raise ValueError('Invalid pore distribution')
    return (1.+(region/threshold)**power)**(-1./power)


def local(faces,uv,image,n):
    import cv2 as cv
    if (faces.ndim!=2 or uv.shape!=faces.shape+(2,) or not np.isfinite(uv).all()
        or uv.min()<-1.e-6 or uv.max()>1.+1.e-6 or image.ndim!=2 or faces.min()<0 or faces.max()>=n):
        raise ValueError('Incomplete UV loops')
    xy=(uv*[1.,-1.]+[0.,1.])*image.shape[1::-1]-.5
    # OpenCV's remap dimensions are limited, including when sampling loop coordinates.
    src=image.astype('f',copy=False)
    sampled=np.concatenate([cv.remap(src,xy[i:i+14000].astype('f'),None,cv.INTER_LINEAR,
                          borderMode=cv.BORDER_REPLICATE) for i in range(0,len(faces),14000)])
    counts=np.bincount(faces.ravel(),minlength=n)
    if not counts.min():
        raise ValueError('Loose vertices')
    return (np.bincount(faces.ravel(),weights=sampled.ravel(),minlength=n)/counts).clip(0.,1.)


def layout(settings):
    import cv2 as cv
    original=s.d.reference()
    mask=TEX/'final/pores.png'
    surf=CP/'04_surface/view0_level1.npz'
    path=ROOT/original['uv']
    plan=dict(surface=digest(surf),chart=digest(path),weight=digest(mask),code=digest(__file__),
           threshold=settings['knee'],power=settings['power'])
    root=path.parent/('bounded-'+signature(None,plan,[])[:14])
    root.mkdir(parents=True,exist_ok=True)
    chart=root/'weights.npz'
    receipt=root/'report.json'
    if not receipt.exists():
        with np.load(path) as z:
            fields={k:z[k] for k in z.files}
        im=cv.imread(str(mask),-1)
        if im is None or im.shape[:2]!=(4096,4096):
            raise ValueError('Missing regional mask')
        if im.ndim==3:
            if not np.array_equal(im[:,:,0],im[:,:,1]):
                raise ValueError('Not a scalar field')
            im=im[:,:,0]
        w=im.astype('f')/np.iinfo(im.dtype).max
        with np.load(surf) as data:
            if not np.array_equal(data['q'],fields['faces']):
                raise ValueError('Wrong pose')
            level=local(data['q'],data['uv'],w,len(fields['posed']))
        amount=soft_knee(level,settings['knee'],settings['power'])
        support=fields['weight']
        weight=(support*amount).astype('f')
        active=(support>.8)&(level>.24)
        if (np.any(weight>support+1.e-6) or np.any((support==0)&(weight!=0)) or
            np.count_nonzero(active)<3500 or np.max(weight*level)>settings['knee']+.0001):
            raise ValueError('Unexpected regional exposure')
        np.savez_compressed(chart,**dict(fields,weight=weight))
        def stats(v):
            return np.percentile(v[active],[0,10,50,90,100]).tolist()
        write(receipt,dict(input=plan,source=stats(level*support),multiplier=stats(amount),result=stats(weight*level),
                       n=int(active.sum()),asset=digest(chart)))
    stamp=read(receipt)
    if stamp['input']!=plan or stamp['asset']!=digest(chart):
        raise ValueError('Mismatched UV weights')
    return dict(original,uv=chart.relative_to(ROOT).as_posix(),geometry=stamp['asset'])


def assess(name,stage,settings,folder=PAGE):
    atlas=layout(settings)
    frames={'control':None,name:settings['depth']}
    validation=stage=='validation'
    config=OPT[stage] if validation else s.OPT[stage]
    required=OPT['min_sites'] if validation else (1 if stage=='pilot' else s.OPT['min_retest'])
    return s.batch(stage,frames,atlas,folder/name,config=config,minimum=required)


def screen(profiles=OPT['profiles'],folder=PAGE):
    trials={}
    finals=[]
    for label,options in profiles.items():
        account=dict(design=options,passed=False)
        rows={}
        for stage in ['pilot','retest']:
            data=assess(label,stage,options,folder)
            account[stage]=digest(folder/label/(stage+'.json'))
            rows.update(data['checked'][label]['sites'])
            if label not in data['order']:
                break
        else:
            if all(s.admit(rows[k]) for k in OPT['primary']):
                account['passed']=True
                account['score']=float(np.mean([s.score(row) for row in rows.values()]))
                finals.append(label)
        trials[label]=account
    finals.sort(key=lambda k:trials[k]['score'])
    result=dict(config=OPT,trials=trials,ranking=finals,winner=None)
    for k in finals:
        confirm=assess(k,'validation',profiles[k],folder)
        trials[k]['validation']=digest(folder/k/'validation.json')
        if k in confirm['order']:
            result['winner']=k
            break
    write(folder/'decision.json',result)
    print('Bounded dermal exposure',finals,result['winner'],flush=True)
    return result


if __name__=='__main__':
    screen()
