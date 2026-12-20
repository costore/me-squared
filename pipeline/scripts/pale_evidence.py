"""Reject extraneous scattering on paths whose measured highlight lacks a visible counterpart."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import shaft_sheen as sh,whisker_paths as wp,goatee as g,pale_fibres as pf
from .regions import smooth

OPT=dict(wp.OPT,**read(ROOT/'configs/pale-evidence.json'))


def fidelity(base,lit,goal,weight,B,px,opt=OPT):
    if (B.shape[0]!=base.size or goal.shape!=base.shape or lit.shape!=base.shape
           or weight.shape!=base.shape or weight.sum()<130. or np.any(weight<0.)):
        raise ValueError('Unregistered photograph, exposure or reserved region')
    def response(x):
        z=x-g.lowpass(x,weight,px*1.42)
        return np.maximum(z-opt['threshold'],0.)
    ref=response(base)
    raw=np.maximum(response(lit)-ref,0.)
    extra=np.maximum(response(goal)-ref,0.)
    eligible=np.maximum(raw-opt['reference'],0.)
    observed=np.minimum(extra,raw)
    def project(a):
        return B.T@(a*weight).ravel()
    amount=project(eligible*raw)
    if amount.sum()<.005:
        raise ValueError('No visible bright paths')
    overlap=project(eligible*observed)
    ratio=overlap/(opt['noise']+amount)
    support=project(eligible)
    scale=ratio*smooth(support/(opt['soft']*3.))
    return scale,dict(responsive=int((amount>opt['noise']).sum()),correlated=int((scale>.25).sum()),
              before=float(amount.sum()),common=float(overlap.sum()))


def damp(base,selected,w,signal,gain):
    if (not 0.<=gain<=4. or selected.shape!=base.shape or len(base)!=len(w)
           or w.shape!=signal.shape or not np.array_equal(base[:,0],selected[:,0])
           or not ((signal>=0.)&(signal<=1.)).all()):
        raise ValueError('Failed scattering consistency check')
    mask=(w*np.minimum(1.,gain*np.sqrt(signal))).astype('f')
    point=base.copy()
    active=mask>.058
    point[active]=selected[active]
    mask[~active]=0.
    return point,mask


def proposals(src,lab,view,zone,opt=OPT):
    from .facial_fibres import store
    from .transport import LUMA
    from .optical_series import check
    from .feedback import load_rgb
    from .camera import Camera
    job=lab/'paths/screen'
    plan=read(job/'plan.json')
    rows=read(job/'series.json')
    scores=sh.measure(view,job,wp.OPT)
    i=sh.choose(scores)
    if (not i or not check(job,rows) or plan['model']!=digest(src/'portrait.blend')
          or plan['zone']!=zone or plan['trials'][i]['params']!=opt['parameters']):
        raise ValueError('No trained scattering signal')
    trial=plan['trials'][i]
    control=plan['trials'][0]
    def path(record):
        f=CP/record['file']
        if digest(f)!=record['sha']:
            raise ValueError('Changed guide placement or treatment')
        return f
    with np.load(path(control['groom'])) as a,np.load(path(trial['groom'])) as b:
        base,desired,r,c=a['p'],b['p'],a['r'],a['c']
        if not np.array_equal(r,b['r']) or not np.array_equal(c,b['c']):
            raise ValueError('Expected motion with unchanged pigment and radius')
    w=np.load(path(trial['field']))
    (x,y,u,v),region,held,px=sh.region(view,zone,opt)
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    xy=cam.project(desired)-.5-[x,y]
    ids,B=pf.partition(xy,w,held.shape,px,opt)
    goal=view['rgb'][y:v,x:u].astype('f')/255.@LUMA
    before,after=[load_rgb(job/f'{k:03d}.png')[y:v,x:u]@LUMA for k in [0,i]]
    activity,proof=fidelity(before,after,goal,region*(~held),B,px,opt)
    grades=np.zeros(len(w))
    grades[ids]=activity
    dest=lab/'fidelity'
    write(dest/'fit.json',dict(parameters=opt,source=digest(job/'series.json'),index=i,
                        analysis=proof,grades=activity,ids=ids))
    print('Paired pale paths',zone,proof,flush=True)
    variants=[]
    for k,level in enumerate(opt['gains']):
        p,mask=damp(base,desired,w,grades,level)
        m=dest/f'{k:02d}.npy'
        if not m.exists():
            np.save(m,mask)
        if not np.array_equal(np.load(m),mask):
            raise ValueError('Different brightness correction')
        field=dict(file=m.relative_to(CP).as_posix(),sha=digest(m),active=int((mask>0).sum()))
        details=dict(controls=[level],moved=int(np.any(p!=base,axis=(1,2)).sum()))
        groom=store(dest/'guides',k,'beard',p,r,c,base[:,0],details)
        variants.append(dict(params=opt['parameters'] if level else control['params'],groom=groom,field=field))
    return variants


def study(src,lab,view,zone,opt=OPT):
    variants=proposals(src,lab,view,zone,opt)
    return sh.study(src,lab/'fidelity',view,zone,opt,variants)
