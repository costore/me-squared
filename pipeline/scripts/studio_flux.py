"""Fit residual incident flux on the first camera and check the second unmodified."""
from . import studio_finish as st
from .common import ROOT,OUT,digest,read,write
from .portrait_meter import display
import cv2 as cv
import numpy as np

PAGE=st.PAGE
OPT=read(ROOT/'configs/studio-flux.json')


def fit(total,lower,upper,drop,lut):
    from scipy.optimize import least_squares
    if (total.shape!=lower.shape or total.shape!=upper.shape or total.shape!=(len(drop),3)
          or len(drop)<512 or not np.isfinite([total,lower,upper]).all() or not np.isfinite(drop).all()):
        raise ValueError('Registered radiometric exposures required')
    total,lower,upper=map(lambda x:x.astype('d'),(total,lower,upper))
    y=np.array([.2126,.7152,.0722])*255.
    def power(v):
        return display(total+lower*v[0]+upper*v[1],lut)@y
    control=power([0.,0.])
    def objective(x):
        return power(x)-control-drop
    result=least_squares(objective,[.04,.09],loss='soft_l1',f_scale=OPT['loss_scale'],
        bounds=([-.18]*2,[OPT['upper_loss']]*2))
    factors=1./(1.-result.x)
    if (not result.success or np.linalg.cond(result.jac)>20. or factors.max()>OPT['limiter']
            or not np.isfinite(factors).all()):
        raise ValueError('Lamps not separable')
    return dict(gains=factors.tolist(),lost=result.x.tolist(),start=float(abs(drop).mean()),
       residual=float(abs(result.fun).mean()),condition=float(np.linalg.cond(result.jac)),count=len(drop))


def unchanged(before,after,factors):
    if (set(before['power'])!=set(after['power']) or
       {k:v for k,v in before.items() if k!='power'}!={k:v for k,v in after.items() if k!='power'}
       or not set(factors)<=set(after['power'])):
        return False
    for key,(watt,*invariants) in before['power'].items():
        value,*new=after['power'][key]
        if new!=invariants or abs(watt*factors.get(key,1.)-value)>2.e-6:
            return False
    return True


def predicted(baseline,posed,key):
    from . import iris_flash as macro
    from .portrait_meter import responses
    source=read(PAGE/'lightgroups.json')
    lab=ROOT/source['folder']
    item=read(lab/'record.json')
    if source['source']!=digest(lab/'record.json'):
        raise ValueError('Angular reference changed')
    transform=macro.setup()[-1]
    lut=responses(transform)[0]
    scene=read(transform/'camera.json')
    camera=read(OUT/'renders/front.json')
    if (scene['look']!=read(next(st.LAB.glob('control-*/receipt.json')))['state']['scene'][0][-1]
         or scene['exposure']!=camera['exposure'] or scene['gamma']!=camera['gamma']):
        raise ValueError('Photometric calibration for another look')
    params=st.OPT['views']['front']
    support=~(st.front.rect(params['halo'])|st.front.rect(params['iris']))
    if read(lab/'plan.json')['bounds']!=params['crop']:
        raise ValueError('Different registration')
    aliases={k:v for v,k in read(lab/'plan.json')['aliases'].items()}
    def sample(image):
        return cv.GaussianBlur(image,(0,0),OPT['blur'])[support][::OPT['step']]
    def get(name):
        code=aliases.get(name,name)
        file=lab/(code+'_0001.exr')
        if digest(file)!=item['files'][code]:
            raise ValueError('Changed basis')
        image=cv.imread(str(file),cv.IMREAD_UNCHANGED)
        return sample(image[:,:,::-1])*2.**scene['exposure']
    report=fit(get('Total'),*(get(n) for n in OPT['features']),
        sample((baseline-posed).astype('f')),lut)
    if report['residual']>report['start']*OPT['reduction']:
        raise ValueError('Non-lamp residual dominates')
    report.update(exposures=digest(lab/'record.json'),look=digest(transform/'display.json'),parent=key)
    return report


def rerun():
    pair=read(PAGE/'pair.json')
    if (pair['settings']!=st.OPT or pair['basis']!=digest(PAGE/'repeat.json') or pair['selection'] is not None
            or st.winner(pair['metrics']) is not None):
        raise ValueError('A failed uncorrected trial is required')
    cases=pair['cases']
    controls,base=st.try_lamps('control',{})
    guides,bare=st.try_lamps('guide',{},True)
    if controls['model']!=cases['control']['model'] or guides['model']!=cases['guide']['model']:
        raise ValueError('Changed control')
    saved=dict(control=controls,guide=guides)
    scores={}
    settings={}
    for key in OPT['attempts']:
        lamps=cases[key]['plan']['adjust']
        prior,measured=st.try_lamps(key,lamps)
        if prior['model']!=cases[key]['model']:
            raise ValueError('Changed starting pose')
        fit=predicted(base['front'],measured['front'],key)
        factors=dict(zip(OPT['features'],fit['gains'],strict=True))
        tag='flux_'+key.rsplit('_',1)[1]
        print(tag,'gain',factors,'residual',fit['residual'],flush=True)
        saved[tag],exposures=st.try_lamps(tag,lamps,factors=factors)
        if not unchanged(controls['state'],saved[tag]['state'],factors):
            raise ValueError('Lighting controls changed')
        settings[tag]=fit
        scores[tag]={v:st.evaluate(v,bare[v],base[v],exposures[v]) for v in st.OPT['views']}
        write(ROOT/saved[tag]['folder']/'score.json',dict(control=controls['model'],
            bare=guides['model'],test=saved[tag]['model'],metrics=scores[tag],calibration=fit))
        print(tag,scores[tag],flush=True)
    result=dict(selection=st.winner(scores),settings=st.OPT,cases=saved,metrics=scores,
             basis=digest(PAGE/'repeat.json'),parent=digest(PAGE/'pair.json'),calibration=settings,
             exposure=OPT)
    write(PAGE/'metered.json',result)
    print('Calibrated',result['selection'],flush=True)
    return result
