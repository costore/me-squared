"""A short optical transition, aligned to individual eyelash emergence rather than a uniform hair fraction."""
import numpy as np
from .common import ROOT,OUT,read,write,digest,CONFIG
from . import follicle_finish as f
from .journal import signature

OPT=read(ROOT/'configs/lash-sleeve.json')
PAGE=f.PAGE/'margin'


def distances(arc,contact,cosine,n,exponent):
    if (arc.ndim!=2 or n<2 or (arc.shape[1]-1)%(n-1) or arc.shape[1]<n or
        contact.shape!=(len(arc),) or cosine.shape!=(len(arc),) or not 0.<=exponent<=1. or
        not np.isfinite(arc).all() or not np.isfinite(contact+cosine).all() or
        np.any(np.diff(arc,axis=1)<=0.) or np.any((cosine<=0.)|(cosine>1.00001)) or
        np.any((contact<=arc[:,0])|(contact>=arc[:,-1]))):
        raise ValueError('Bad lash contact field')
    step=(arc.shape[1]-1)//(n-1)
    return (arc[:,::step]-contact[:,None])*np.clip(cosine[:,None],.29,1.)**exponent


def edge(base,trial):
    if (base.ndim!=2 or base.shape!=trial.shape or base.shape[1]!=25 or len(base)<32
        or not np.isfinite(base+trial).all()):
        raise ValueError('Expected 25 longitudinal readings along all visible lashes')
    def metrics(c):
        smooth=(c[:,:-2]+2.*c[:,1:-1]+c[:,2:])*.25
        grad=np.maximum(0.,np.diff(smooth,axis=1)[:,2:21])
        x=np.arange(-5.5,13.5)
        weights=grad**1.5
        mean=(weights@x)/np.maximum(.001,weights.sum(1))
        return grad.max(axis=1),mean,np.maximum(0.,smooth[:,8:]).mean(1),np.maximum(0.,smooth[:,17:]).mean(1)
    p,q,r,s=metrics(base)
    k=(r>3.)&(p>1.55)&(s>1.)
    if k.sum()<30:
        raise ValueError('Insufficient visible lash examples')
    a,b,c,d=metrics(trial)
    quant=lambda t:float(np.percentile(a[k],t)/np.percentile(p[k],t))
    return dict(peak=quant(80),late=quant(97),offset=float(np.median((b-q)[k])),
             visible=float(c[k].mean()/r[k].mean()),end=float(d[k].mean()/s[k].mean()))


def quality(record):
    return (set(record)==set(OPT['limits']) and
            all(a<=record[k]<=b for k,(a,b) in OPT['limits'].items()))


def record(bare,initial,reference,trial,config):
    import cv2 as cv
    scores=f.compare(bare,initial,trial,config)
    original=f.safe(scores)
    n=CONFIG['groom']['lash_upper']
    data=read(f.PAGE/'atlas.json')
    with np.load(ROOT/data['geometry']) as z:
        points=f.coordinates(z['xy'][:n],z['index'][:n],config['width'],config['crop'])['root']
    def view(img):
        exposed=cv.cvtColor(bare-img,cv.COLOR_RGB2GRAY)*255.
        val=cv.remap(exposed,points.reshape(n,-1,2),None,cv.INTER_LINEAR).reshape(points.shape[:3])
        return val[:,:,1:4].max(axis=2)
    m=edge(view(reference),view(trial))
    cost=.63*m['peak']+.37*m['late']+.13*abs(m['offset'])+.28*abs(1.-m['visible'])
    return dict(initial=scores,judge=original,prior=m,cost=cost,accepted=bool(original['approved'] and quality(m)))


def design(name,values):
    from .runtime import blender
    from .fibre_proofs import setup_contact
    from .production_batches import on
    label,model,data,prior=setup_contact()
    atlas=data['atlas']
    verified=read(f.PAGE/'proof.json')
    if not verified['approved'] or verified['label']!=label or verified['sha']!=prior['sha']:
        raise ValueError('Original lens plate required')
    field=dict(geometry=atlas['geometry'],sha=atlas['plan']['contacts'],count=atlas['n'],field=OPT['field'],values=values)
    cfg=dict(input=prior['sha'],field=field,pose=read(OUT/'renders/eye.json')['camera_matrix'],
              worker=digest(ROOT/'scripts/probe_lash_sleeve.py'),formula=digest(__file__))
    trial=model.parent/('exit-'+name+'-'+signature(None,cfg,[])[:10])
    doc=trial/'design.json'
    if not doc.exists():
        write(doc,cfg)
    if read(doc)!=cfg:
        raise ValueError('Changed design')
    receipt=trial/'saved.json'
    if not receipt.is_file():
        with on('CPU'):
            blender('Root gradient '+name,'probe_lash_sleeve','edit',doc,file=model,log=trial/'setup.log')
    dest=trial/'portrait.blend'
    proof=read(receipt)
    if proof['sha']!=digest(dest) or proof['input']!=digest(doc):
        raise ValueError('Unconfirmed design')
    return dest,cfg,proof


def frame(name,profile,stage):
    from .runtime import blender
    from .production_batches import on
    from . import pixel_audit
    model,req,proof=design(name,profile)
    spec=dict(sensor=f.OPT[stage],input=proof['sha'],worker=req['worker'],
              border=digest(ROOT/'scripts/probe_iris_flash.py'))
    folder=model.parent/(stage+'-'+signature(None,spec,[])[:12])
    doc=folder/'exposure.json'
    if not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Unregistered sensor')
    receipt=folder/'receipt.json'
    if not receipt.exists():
        with on('CPU'):
            blender('Shaft emergence '+stage+' '+name,'probe_lash_sleeve','capture',doc,
                       file=model,log=folder/'cycles.log')
    data=read(receipt)
    file=folder/'eye.png'
    if (data['input']!=digest(doc) or data['image']!=digest(file) or not pixel_audit.file(file)['ok']
       or data['engine']!='CPU' or data['spp']!=spec['sensor']['samples'] or data['seed']!=spec['sensor']['seed']):
        raise ValueError('Unconfirmed camera')
    return dict(asset=proof,model=model.relative_to(ROOT).as_posix(),frame=file.relative_to(ROOT).as_posix(),exposure=data)


def run(stage,profiles,folder):
    from .iris_flash import rgb16
    from .production_batches import on
    original=read(f.PAGE/(stage+'.json'))
    source=read(f.PAGE/'proof.json')
    label=source['label']
    refs={}
    with on('CPU'):
        for k in ['bare','control',label]:
            row=f.plate(k,stage)
            path=ROOT/row['frame']
            if (digest(path)!=original['frames'][k]['exposure']['image'] or row['exposure']['engine']!='CPU'
                or row['exposure']['image']!=digest(path)):
                raise ValueError('Unregistered macro reference')
            refs[k]=rgb16(path)
    values={}
    for name,profile in profiles.items():
        row=frame(name,profile,stage)
        assessment=record(*refs.values(),rgb16(ROOT/row['frame']),f.OPT[stage])
        values[name]=dict(plate=row,score=assessment)
        print('Junction',stage,name,assessment['prior'],assessment['judge']['gates'],assessment['accepted'],flush=True)
        write((ROOT/row['frame']).parent/'verdict.json',assessment)
    chosen=[name for name,z in values.items() if z['score']['accepted']]
    chosen.sort(key=lambda k:values[k]['score']['cost'])
    report=dict(profiles=profiles,original=digest(f.PAGE/(stage+'.json')),settings=OPT,results=values,accepted=chosen)
    write(folder/(stage+'.json'),report)
    return chosen


def study(profiles=OPT['profiles'],folder=PAGE):
    pilot=run('pilot',profiles,folder)
    choice=dict(pilot=digest(folder/'pilot.json'),held=None,winner=None)
    if pilot:
        qualified=run('held',{k:profiles[k] for k in pilot[:OPT['confirm']]},folder)
        choice.update(held=digest(folder/'held.json'),winner=next(iter(qualified),None))
    write(folder/'decision.json',choice)
    print('Eyelash optical margin',choice,flush=True)
    return choice


if __name__=='__main__':
    study()
