"""Estimate pigmentation visible at different places along the two separately fitted brows."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from .feedback import WORK,load_rgb
from .transport import LUMA
from . import coded_fibres as radiance
from .finesse import GuideFailure

OPT=read(ROOT/'configs/brow-albedo.json')


def coat(prior,target,area,params):
    base,dark,gain,budget,cap=params
    if (np.shape(prior)!=np.shape(area) or np.shape(target)!=np.shape(area)
        or not np.isfinite([prior,target,area]).all() or np.any(area<0.) or area.sum()<=0.
        or not all(np.all((a>=0.)&(a<=1.)) for a in (prior,target))
        or not (0.<=base<=cap<=1. and 0.<=dark<=1. and 0.<=gain<=1. and 0.<budget<.2)):
        raise ValueError('Invalid curve opacity budget')
    delta=target-prior
    negative=np.minimum(0.,delta)*dark
    weight=np.clip(area/np.mean(area),.26,3.)**(-.26)
    positive=np.clip(delta,0.,base)+np.maximum(0.,delta-base)*gain*weight
    positive=np.minimum(positive,np.maximum(0.,cap-prior))
    room=budget-np.average(negative,weights=area)
    positive*=min(1.,room/max(.000000001,np.average(positive,weights=area)))
    return np.clip(prior+negative+positive,0.,1.).astype(prior.dtype)


def measure(ref,img,mask,keep,px):
    from .regions import blur
    w=mask*keep
    if w.sum()<32:
        raise ValueError('No brow support')
    def avg(z):
        return float(np.average(z,weights=w))
    def residual(a):
        v=a*w
        def filter_masked(r):
            return blur(v,r*px)/np.maximum(.0001,blur(w,r*px))
        shade=filter_masked(5.3)
        fine=a-filter_masked(1.45)
        return [a,shade,fine,np.maximum(0.,fine-.031),np.maximum(0.,-fine-.031)]
    u,v=residual(ref),residual(img)
    raw,low,local,bright,line=[avg(abs(a-b)) for a,b in zip(u,v)]
    bias=abs(avg(ref-img))
    energy=lambda x:np.sqrt(avg(x*x))
    power=abs(energy(u[2])-energy(v[2]))
    cost=raw+.873*low+1.51*local+1.734*bright+1.466*line+.525*power+.345*bias
    return dict(cost=float(cost),low=low,local=local,raw=raw,bright=bright,line=line,bias=bias,power=power)


def qualified(a,b,opt=OPT):
    g=opt['limits']
    x,y=a['held'],b['held']
    return bool(b['fit']['cost']<g['fit']*a['fit']['cost'] and y['cost']<g['held']*x['cost']
            and all(y[k]<=g[k]*x[k]+1.e-8 for k in ['bright','line','low','raw','power'])
            and y['bias']<=x['bias']+g['bias'])


def acquire(parent,lab,view,opt=OPT):
    """The calibration exposures are one paired CPU job when the HIP queue is unstable."""
    w=lab/'codes'
    s=opt['calibration']
    request=radiance.capture(parent,w,view,'brows',s)
    fit=w/'solve.json'
    if not fit.is_file() or not (w/'pigment.npy').is_file():
        radiance.solve(w,view,s)
    evidence=read(fit)
    a,b,gain=opt['quality']
    check=evidence['holdout_exposures']
    if check['cosine']<a or check['fractional_error']>b or evidence['gain']<gain:
        raise GuideFailure('The paired brow response was not predictable on reserved exposures or locations')
    return dict(basis=digest(w/'codes.json'),observed=digest(w/'status.json'),
               source=request['portrait'],selected=request['selected'],test=evidence)


def bracketing(parent,lab,view,opt=OPT):
    from .runtime import blender
    fit=acquire(parent,lab,view,opt)
    w=lab/'codes'
    dst=lab/'optical'
    dst.mkdir(exist_ok=True)
    initial=np.load(w/'patterns.npy')[0]
    raw=np.load(w/'pigment.npy')
    with np.load(w/'meta.npz') as meta:
        ids,area=meta['ids'],meta['area']
    series=np.tile(initial,(len(opt['variants'])+1,1))
    for i,v in enumerate(opt['variants'],1):
        series[i,ids]=coat(initial[ids],raw[ids],area,v)
    path=dst/'patterns.npy'
    np.save(path,series)
    doc=dst/'codes.json'
    spec=dict(read(w/'codes.json'),seed=opt['seed'],samples=opt['samples'],patterns=digest(path),
              source=digest(w/'solve.json'),ranges=opt['variants'])
    if doc.is_file() and read(doc)!=spec:
        raise ValueError('Changed calibrated shaft bracket')
    write(doc,spec)
    if not (dst/'status.json').exists():
        blender('Draw individually measured brows','probe_codes',dst,file=parent/'portrait.blend',log=dst/'cycles.log')
    check=read(dst/'status.json')
    if check['spec']!=digest(doc) or len(check['rows'])!=len(series):
        raise ValueError('Missing or stale brow exposure')
    for i,row in enumerate(check['rows']):
        if row!=dict(index=i,spec=digest(doc),sha=digest(dst/f'{i:03d}.png')):
            raise ValueError('Changed measured shaft exposure')
    return fit


def reader(lab,view):
    spec=read(lab/'codes/codes.json')
    a,b,c,d=spec['box']
    target,_,weight,m,train=radiance.inputs(lab/'codes',view)
    def judge(path):
        y=load_rgb(path,spec['wh'])[b:d,a:c]@LUMA
        px=float(m['scale'])
        return dict(fit=measure(target,y,weight,train,px),held=measure(target,y,weight,~train,px))
    return judge


def choice(fit,opt=OPT):
    """Apply the optical constraints during fitting, before comparing unseen pixels."""
    initial=dict(fit=fit[0],held=fit[0])
    valid=[i for i,x in enumerate(fit) if qualified(initial,dict(fit=x,held=x),opt)]
    return min(valid,key=lambda i:fit[i]['cost'],default=0)


def selection(parent,lab,view,opt=OPT):
    evidence=bracketing(parent,lab,view,opt)
    dst=lab/'optical'
    photos=reader(lab,view)
    rows=[]
    for i in range(1+len(opt['variants'])):
        result=photos(dst/f'{i:03d}.png')
        rows.append(result)
        print('Brow response',i,*[round(result[q][k],6) for q in ('fit','held')
                    for k in ['cost','bright','power','bias']],flush=True)
    k=choice([r['fit'] for r in rows],opt)
    out=dict(chosen=k,accepted=qualified(rows[0],rows[k],opt),evidence=evidence,
             bracket=digest(dst/'status.json'),scores=rows)
    write(lab/'selection.json',out)
    return out


def source(parent):
    original=WORK/read(WORK/'flanks.json')['best']
    a,b=(read(k/'params.json') for k in (original,parent))
    if (any(a[k]!=b[k] for k in ['camera','light','groom','hair_variant','glasses']) or
        any(a['optical_scene'][k]!=b['optical_scene'][k] for k in ['filament','sensor','bevel'])
        or any(digest(original/k)!=digest(parent/k) for k in ['delta.npy','bindings.npz','optics.npz'])):
        return parent
    return original


def proposal(parent,folder,cfg,view):
    """Measure 64 distinct Walsh exposures and two independent mixtures of visible brow shafts, with unchanged roots and a shared optical path. Constrain the per-curve pigment by projected area. Validate under a second sampling seed and on the entire portrait."""
    lab=folder/'brow_albedo'
    src=source(parent)
    outcome=selection(src,lab,view)
    if not outcome['accepted']:
        raise GuideFailure('Fitted brow colour did not generalize to the other observed pixels')
    tones=np.load(lab/'optical/patterns.npy')
    saved=folder/'brow.npy'
    solution=tones[outcome['chosen']]
    np.save(saved,solution)
    cfg['optical_scene']['filament']['brows'].update(file=str(saved.relative_to(CP)),sha=digest(saved))
    cfg['quality']=OPT['confirm_samples']
    return dict(options=OPT,measurement=src.name,applied=outcome['chosen'],record=digest(lab/'selection.json'),
                total=len(solution),changed=int((abs(solution-tones[0])>.001).sum()),
                bright=int((solution>.12).sum()),weighted=outcome['evidence'])


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .analyze_photos import selected
    judge=reader(folder/'brow_albedo',selected()[0])
    a,b=[judge(d/'matched.png') for d in (parent,folder)]
    check=consistency(parent,folder,before,after,['brows','skin'])
    g=OPT['limits']
    ok=(qualified(a,b) and check['dino'][1]<check['dino'][0]*g['dino'] and
        check['regional'][1,0]<check['regional'][0,0]*g['brows'] and
        check['delta_e'][1,0]<check['delta_e'][0,0]+g['color'] and
        check['aligned'][1]>check['aligned'][0]-g['shared'])
    return bool(ok),dict(before=a,after=b,**check)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    parent=WORK/read(WORK/'lacrimal.json')['best']
    ready='brows' in read(parent/'params.json').get('optical_scene',{}).get('filament',{})
    search(sys.modules[__name__],'lacrimal','brow_albedo','p145_keratin',
           'front bare_face face eye right45 left45','' if ready else 'No identified eyebrow shafts',
           errors=(GuideFailure,))
