"""Joint sensor and large-frame study of local reflectance near hair roots."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import sub_labial as s

OPT=dict(s.OPT,**read(ROOT/'configs/root-band.json'))


def band(img,sites,opt=OPT):
    """Measure an intermediate spatial band in the source albedo at its native UV scale."""
    import cv2 as cv
    from .transport import LUMA
    y,x=sites['y'],sites['x']
    sigma=np.asarray(opt['contrast']['sigma'])*img.shape[0]/4096.
    if img.shape[0]<1024:
        sigma=np.asarray(opt['contrast']['sigma'])
    pad=int(np.ceil(4.*sigma.max()))
    a,b=max(0,y.min()-pad),max(0,x.min()-pad)
    g=img[a:y.max()+pad+1,b:x.max()+pad+1].astype('d')
    if img.dtype==np.uint16:
        g/=65535.
    g=g@LUMA
    narrow,wide=[cv.GaussianBlur(g,(0,0),v) for v in sigma]
    return (narrow-wide)[y-a,x-b]


def apply(rgb,h,w,gain,opt=OPT):
    cfg=opt['contrast']
    if (not 0.<=gain<=cfg['upper'] or h.shape!=w.shape or rgb.shape!=(len(h),3)
             or not np.isfinite(h).all() or w.min()<0. or w.max()>1.):
        raise ValueError('Invalid intrinsic detail')
    max_change=cfg['clamp']
    return np.clip(rgb+(w*max_change*np.tanh(h*gain/max_change))[:,None],0.,1.)


def choose(sensor,plate,opt=OPT):
    """Do not use held patches or the validation seeds to choose the treatment."""
    cfg=opt['contrast']
    if len(sensor)<2 or len(sensor)!=len(plate):
        raise ValueError('Unpaired resolution sweep')
    def cost(rows):
        ref=rows[0]['fit']
        def error(x):
            loss=x['score']
            extra=max(0.,x['texture']-cfg['frequency_goal']*ref['texture'])
            return loss+cfg['amplitude_penalty']*extra
        return np.array([error(v['fit']) for v in rows])
    c=(1.-cfg['weight'])*cost(sensor)+cfg['weight']*cost(plate)
    if not np.isfinite(c).all():
        raise ValueError('Unresolved texture score')
    return int(np.argmin(c))


def controls(src,lab,view,context,opt=OPT):
    import cv2 as cv
    from .facial_fibres import store
    from .feedback import load_rgb
    observed=s.calibrate(src,lab,view,context,opt)
    (a,b,c,d),xy,w,h=s.footprint(view,opt)
    goal=view['rgb'][b:d,a:c].astype('f')/255.
    raw=np.stack([load_rgb(observed/f'{i:03d}.png')[b:d,a:c] for i in range(len(opt['probes']))])
    coef,estimate=s.fit(goal,raw,w*(~h),xy,0.,s.origin(view)[1],opt)
    ctx,sites=context
    f=src/'albedo.png'
    signal=band(cv.imread(str(f),-1)[:,:,::-1],sites,opt)
    proof=dict(estimate=estimate,coefficient=coef,source=digest(observed/'series.json'),
               version=src.name,contrast_rms=float(signal.std()),options=opt)
    write(lab/'fit.json',proof)
    g=store(lab/'solutions/curves',0,'beard',ctx['p'],ctx['r'],ctx['c'],ctx['roots'],
            dict(controls=[0.],contact=dict(moved=0,reverted=0)))
    rows=[]
    for i,(dose,gain) in enumerate(opt['contrast']['probes']):
        if not dose and not gain:
            folder,albedo=src,dict(sha=digest(f))
        else:
            folder=lab/'solutions'/('level-%02d'%i)
            albedo=s.texture(f,folder,sites,coef*dose,opt,
                  detail=lambda x:apply(x,signal,sites['w'],gain,opt))
        rows.append(dict(params=[i,float(dose),float(gain)],folder=folder.relative_to(CP).as_posix(),
                         channels=dict(albedo=albedo),groom=g))
    return rows


def compare(folder,view,opt=OPT):
    from .feedback import load_rgb
    (a,b,c,d),_,w,h=s.footprint(view,opt)
    px=s.origin(view)[1]
    goal=view['rgb'][b:d,a:c].astype('f')/255.
    plan=read(folder/'plan.json')
    frames=[load_rgb(folder/f'{i:03d}.png',plan['original'])[b:d,a:c] for i in range(len(plan['trials']))]
    return [s.metrics(goal,x,w,h,px) for x in frames]


def study(src,lab,view,opt=OPT):
    trials=controls(src,lab,view,s.setup(src,view),opt)
    seed={opt['measurement']['seed']}
    def measure(stage,values):
        group=s.capture(src,lab/stage,view,values,stage,opt)
        config=read(group/'plan.json')
        if config['seed'] in seed:
            raise ValueError('No independent samples')
        seed.add(config['seed'])
        scores=compare(group,view,opt)
        print(stage,np.round([[q[k]['score'] for k in ['fit','held']] for q in scores],6),flush=True)
        return dict(measures=scores,seed=config['seed'],size=config['resolution'],samples=config['samples'],
              folder=group.relative_to(lab).as_posix(),sha=digest(group/'series.json'))
    normal=measure('screen',trials)
    large=measure('print_screen',trials)
    i=choose(normal['measures'],large['measures'],opt)
    result=dict(source=digest(src/'portrait.blend'),choice=i,control=trials[i],
                fit=digest(lab/'fit.json'),qualified=False)
    for key,stats in [('screen',normal),('print_screen',large)]:
        pair=stats['measures']
        stats.update(index=i,retained=bool(i and s.pass_pair(pair[0],pair[i],opt)))
        write(lab/(key+'.json'),stats)
        result[key]=digest(lab/(key+'.json'))
    if i:
        verified=[normal['retained'],large['retained']]
        for name in ['verification','large']:
            test=measure(name,[trials[0],trials[i]])
            test.update(s.decision(test['measures'],opt))
            write(lab/(name+'.json'),test)
            result[name]=digest(lab/(name+'.json'))
            verified.append(test['retained'])
        result['qualified']=all(verified)
    write(lab/'decision.json',result)
    return result


def verify(primary,large,repeat,more):
    if (primary['trials']!=large['trials'] or large['resolution']!=more['resolution']
          or repeat['resolution']!=primary['resolution'] or max(large['resolution'])<4096 or
          len({q['seed'] for q in (primary,large,repeat,more)})!=4):
        raise ValueError('Different candidates, resolution or repeated samples in the second screen')
