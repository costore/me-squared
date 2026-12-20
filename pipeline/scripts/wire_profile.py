"""Estimate smooth spectacle section parameters via finite-difference Cycles probes."""
import numpy as np
from .common import read,write,ROOT,CP,digest
from .feedback import WORK,load_rgb
from . import bevel
from .transport import LUMA

OPT=read(ROOT/'configs/wire-profile.json')


def modes(n,bands):
    phase=np.arange(n)[:,None]*np.arange(1,bands+1)[None,:]*2.*np.pi/n
    return np.column_stack([np.ones(n),np.cos(phase),np.sin(phase)])


def field(coeff,basis,limits):
    v=np.tanh(basis@coeff)
    return v*limits,lambda grad:basis.T@(grad*(1.-v**2)*limits)


def loss(c,pack):
    """Robust radiometric residual and a penalty on curvature of the measured stock."""
    coeff=c.reshape(-1,4)
    val,back=field(coeff,pack['modes'],pack['limits'])
    diff=pack['diff']+np.sum(pack['J']*val[:,None],2)
    knee=pack.get('knee',.087)
    val=np.hypot(knee,diff)
    weight=pack['weight']/np.sum(pack['weight'])
    residual=np.sum(weight*(val-knee))
    penalty=pack['penalty']
    frequencies=np.arange(1,len(c)//8+1)
    diagonal=penalty*(1.+.011*np.r_[0,frequencies,frequencies]**4)[:,None]
    slope=np.sum((weight*diff/val)[:,:,None]*pack['J'],axis=1)
    reg=np.sum(diagonal*coeff**2)
    return residual+reg,(back(slope)+2.*diagonal*coeff).ravel()


def take(items,opt=OPT):
    """Select the bracket with the best *training* profiles, then test the winner once."""
    return min([0]+[i for i,q in enumerate(items[1:],1) if q['safe']],key=lambda i:items[i]['fit']['score'])


def policy(old,new,opt=OPT):
    gate=opt['safety']
    return bool(new['safe'] and new['fit']['score']<old['fit']['score']*gate['improvement']
                and new['held']['score']<old['held']['score']*gate['held']
                and all(new['held'][k]<=old['held'][k]*gate[k]
                        for k in ('width','center','edge','core')))


class FrameRejected(ValueError):
    pass


def substrate(cfg,opt=OPT):
    b=cfg['optical_scene']['bevel']
    g=cfg['glasses']
    finishes=[]
    for paint,alloy,roughness,polish,clear,coat in opt['finish']:
        finishes.append(dict(paint=(np.array(b['paint'])*paint).tolist(),alloy=(np.array(b['insert'])*alloy).tolist(),
               roughness=g['rim_roughness']*roughness,polish=b['polish']*polish,clear=.077*clear,coat=.42*coat))
    return finishes


def layout(parent,view):
    source,_,cam,px=bevel.observations(view,parent)
    with np.load(parent/'optics.npz') as data:
        rims=data['rims']
    center=np.vstack([cam.project(rim) for rim in rims])
    margin=20.*px
    box=np.r_[np.floor(center.min(0)-margin),np.ceil(center.max(0)+margin)].astype(int)
    if (box[:2]<0).any() or (box[2:]>source.shape[1::-1]).any():
        raise FrameRejected('Cropped eyewire')
    return dict(box=box.tolist(),wh=list(source.shape[1::-1])),source,cam,px,rims


def render(parent,folder,setup,options,samples,seed):
    from .runtime import blender
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'request.json'
    job=dict(**setup,samples=samples,seed=seed,sha=digest(parent/'portrait.blend'),options=options)
    if path.exists() and read(path)!=job:
        raise ValueError('Changed cross-section series')
    write(path,job)
    if not (folder/'result.json').exists():
        blender('Section sweep','probe_frame',folder,file=parent/'portrait.blend',log=folder/'cycles.log')
    result=read(folder/'result.json')
    if result['request']!=digest(path) or len(result['rows'])!=len(options):
        raise ValueError('Incomplete cross-section series')
    files=[folder/('%02d.png'%i) for i in range(len(options))]
    for path,row in zip(files,result['rows']):
        if digest(path)!=row['image'] or not all(q['safe'] for q in row['stats']):
            raise ValueError('Invalid wire probe')
    return files


def capture(parent,folder,view,opt=OPT):
    setup,source,cam,px,rims=layout(parent,view)
    initial=substrate(read(parent/'params.json'),opt)[0]
    delta=np.diag(opt['step'])
    frames=[dict(shapes=np.broadcast_to(t,(*rims.shape[:2],4)).tolist(),finish=initial)
             for t in np.vstack([np.zeros(4),delta,-delta])]
    return render(parent,folder/'survey',setup,frames,opt['probe_samples'],opt['seed'])


def describe(signal):
    d=np.linspace(-10.,10.,81)
    return dict(samples=signal,**bevel.assess(signal,d,1.))


def weights(truth):
    # Reduce the contribution of the hinges, bridge and specular flare.
    confidence=np.clip(truth['contrast']/.237,.08,1.)**1.34
    confidence*=np.exp(-.5*(truth['center']/1.36)**2)
    confidence*=np.clip((7.6-truth['width'])/1.86,.14,1.)
    return confidence


def score(truth,image,weight,reserve):
    d=np.linspace(-10.,10.,81)
    residual=abs(truth['samples']-image['samples'])
    center=abs(d)<2.14
    edge=(abs(d)>=2.14)&(abs(d)<5.48)
    def stats(train):
        def avg(v):
            return float(np.average(v[train],weights=weight[train]))
        core=avg(residual[:,center].mean(1))
        rim=avg(residual[:,edge].mean(1))
        lit=avg(abs(truth['roll']-image['roll']))
        pos=avg(abs(truth['center']-image['center']))
        width=avg(abs(truth['width']-image['width']))
        return dict(core=core,edge=rim,bright=lit,center=pos,width=width,
                    score=.83*core+1.12*rim+.28*lit+.047*pos+.023*width)
    return dict(fit=stats(~reserve),held=stats(reserve))


def fit(target,current,J,w,held,opt=OPT):
    from scipy.optimize import minimize
    basis=modes(len(w),opt['bands'])
    r=np.linspace(-10.,10.,81)
    factor=sum(scale*np.exp(-((r-at)/spread)**4) for at,spread,scale in opt['target_masks'])
    use=w*(~held)
    if use.sum()<.23*len(w) or w[held].sum()<.14*held.sum():
        raise FrameRejected('Too few clear sections')
    pack=dict(modes=basis,diff=current-target,J=J,weight=use[:,None]*factor,
              penalty=opt['penalty'],limits=np.array(opt['limits']),knee=opt['knee'])
    initial=np.zeros(4*basis.shape[1])
    result=minimize(loss,initial,args=(pack,),method='L-BFGS-B',jac=True,
                    options=dict(maxiter=opt['iterations'],ftol=1.e-10,gtol=1.e-8))
    params=field(result.x.reshape(-1,4),basis,pack['limits'])[0]
    if not np.isfinite(params).all():
        raise FrameRejected('Undefined change in thickness')
    return dict(field=params,coef=result.x,initial=loss(initial,pack)[0],predicted=result.fun,
         iterations=result.nit,converged=result.success,limits=np.max(abs(params),0))


def physical(report):
    from .mount import connected
    return bool(report['surfaces'] and connected(report['joints']) and all(
        item['min_gap_mm']>0. and not item['crossings'] and not item['negative_samples']
        for item in report['surfaces'].values()))


def reader(parent,view,opt=OPT):
    import cv2 as cv
    setup,source,cam,px,rims=layout(parent,view)
    def measure(image):
        return [bevel.profile(image,r,cam,px)[0].astype('d') for r in rims]
    target=[describe(q) for q in measure(source)]
    planes=[weights(data) for data in target]
    hold=[np.arange(len(q))//opt['reserve_span']%opt['reserve_period']==opt['reserve_at'] for q in rims]
    def profiles(path):
        return measure(cv.cvtColor(load_rgb(path,setup['wh']),cv.COLOR_RGB2GRAY))
    def judge(path):
        values=[score(a,describe(b),w,h) for a,b,w,h in zip(target,profiles(path),planes,hold)]
        stats={t:{k:np.mean([v[t][k] for v in values]) for k in values[0][t]} for t in ['fit','held']}
        return dict(**stats,safe=True,eyes=values)
    return profiles,target,planes,hold,judge


def solve(parent,folder,view,opt=OPT):
    photos=capture(parent,folder,view,opt)
    profiles,target,planes,hold,judge=reader(parent,view,opt)
    current=np.array([profiles(img) for img in photos])
    J=((current[1:5]-current[5:])/(2.*np.array(opt['step'])[:,None,None,None])).transpose(1,2,3,0)
    solutions=[fit(d['samples'],x,j,w,h,opt) for d,x,j,w,h in zip(target,current[0],J,planes,hold)]
    write(folder/'solution.json',dict(rings=solutions,options=opt,controls=digest(folder/'survey/result.json')))
    return np.array([solution['field'] for solution in solutions])


def check(parent,folder,view,opt=OPT):
    val=solve(parent,folder,view,opt)
    setup=layout(parent,view)[0]
    finishes=substrate(read(parent/'params.json'),opt)
    options=[dict(shapes=(val*z).tolist(),finish=finishes[k]) for z,k in [[0.,0]]+opt['taps']]
    frames=render(parent,folder/'check',setup,options,opt['validation_samples'],opt['seed']+1)
    judge=reader(parent,view,opt)[-1]
    items=[]
    for i,img in enumerate(frames):
        item=judge(img)
        items.append(item)
        values=[round(item[t][k],5) for t in ['fit','held'] for k in ['score','core','edge','width','center']]
        print('Profile',i,*values,flush=True)
    best=take(items,opt)
    data=dict(scores=items,pick=best,selected=options[best],pass_held=policy(items[0],items[best],opt))
    write(folder/'selection.json',data)
    return data


def proposal(parent,folder,cfg,view):
    """Estimate the position, thickness and attached metal bevel at 320 stations. Fit against measured Cycles perturbations. Keep the lens, camera, temples and face fixed. Verify on separate arcs and rendering seeds."""
    study=folder/'wire'
    data=check(parent,study,view)
    if not data['pass_held']:
        raise FrameRejected('Unconfirmed change on the withheld arcs')
    cfg['quality']=OPT['samples']
    cfg['optical_scene'].setdefault('detailed',{}).setdefault('optics',{})['frame']=data['selected']
    return dict(choice=data['pick'],study=digest(study/'selection.json'),
                solution=digest(study/'solution.json'),options=OPT)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .rim_section import score_shadow
    from .postauricular import validate_assembly
    view=selected()[0]
    judge=reader(parent,view)[-1]
    a,b=[judge(p/'matched.png') for p in (parent,folder)]
    stats=consistency(parent,folder,before,after,['glasses','eyes'])
    report=validate_assembly(folder,folder/'mount')
    shadow=score_shadow(view,parent,folder) if view.get('ann',{}).get('cast_shadow_bands') else None
    safe=physical(report)
    g=OPT['safety']
    if shadow is not None:
        safe=safe and (shadow[2][::2]>=shadow[1][::2]-g['shadow']).all()
    ok=bool(safe and policy(a,b) and stats['dino'][1]<stats['dino'][0]*g['dino']
               and stats['aligned'][1]>stats['aligned'][0]-g['identity']
               and stats['regional'][1,0]<stats['regional'][0,0]*g['glasses']
               and stats['delta_e'][1,0]<stats['delta_e'][0,0]*g['delta_e'])
    return ok,dict(**stats,calibrated=[a,b],safe=bool(safe),frame_clear=physical(report),shadow=shadow)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    parent=WORK/read(WORK/'crown_fit.json')['best']
    cfg=read(parent/'params.json')
    ready=cfg.get('glasses',{}).get('precision') and cfg.get('optical_scene',{}).get('bevel')
    reason='' if ready else 'No registered spectacle cross-section'
    search(sys.modules[__name__],'crown_fit','wire_profile','p139_section',
           'front face left45 right45 right90',reason,errors=(FrameRejected,))
