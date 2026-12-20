"""Estimate scattering of pale beard fibres, without altering the dark population."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from .regions import smooth,blur

OPT=read(ROOT/'configs/shaft-sheen.json')


def domain(xy,zone,opt=OPT):
    x,y=xy[...,0],xy[...,1]
    cx,cy,width,height,sx,sy=opt['zones'][zone]['limits']
    return smooth((width-np.abs(x-cx))/sx)*smooth((height-np.abs(y-cy))/sy)


def support(xy,p,tones,zone,opt=OPT):
    low,hi=opt['mask']
    field=domain(xy,zone,opt).mean(axis=1)
    return (field*smooth((tones-low)/(hi-low))*
            smooth((p[:,0,2]-opt['zones'][zone]['z'])/12.)).astype('f')


def calibre(r,w,gain,opt=OPT):
    if (not 0<=gain<=1.2 or not np.isfinite(w).all() or w.min()<0. or w.max()>1. or
            w.shape!=(len(r),) or not np.isfinite(r).all() or r.min()<=0.):
        raise ValueError('Invalid shaft calibre')
    factor=1.+gain*w[:,None]
    return np.minimum(np.maximum(opt['max_mm'],r),r*factor).astype(r.dtype)


def score(goal,current,weight,h,px):
    if goal.shape!=current.shape or goal.shape!=weight.shape or not np.isfinite(current).all():
        raise ValueError('Invalid projected scattering samples')
    result={}
    for region,valid in [('fit',~h),('held',h)]:
        w=(weight*valid).astype('d')
        if w.sum()<98:
            raise ValueError('Insufficient highlighted samples')
        def bands(a):
            def low(s):
                return blur(w*a,s*px)/np.maximum(1.e-7,blur(w,s*px))
            f=a-low(1.48)
            return [np.maximum(f-.027,0.),np.maximum(-f-.024,0.),f,low(3.3),a]
        def mean(t):
            return float(np.average(t,weights=w))
        def rms(t):
            return np.sqrt(mean(t*t))
        a,b=bands(goal),bands(current)
        pale,dark,texture,shade,broad=[mean(abs(x-y)) for x,y in zip(a,b)]
        contrast=abs(rms(a[0])-rms(b[0]))
        density=abs(rms(a[1])-rms(b[1]))
        loss=(pale*1.97+contrast*1.43+dark+texture+shade+broad+.69*density)
        result[region]=dict(loss=loss,pale=pale,contrast=contrast,shade=shade,broad=broad,
                           dark=dark,density=density,texture=texture,light_power=rms(b[0]),
                           photo_power=rms(a[0]))
    return result


def better(before,after,opt=OPT):
    gate=opt['gate']
    for part in ('fit','held'):
        a,b=before[part],after[part]
        if not b['loss']<gate[part]*a['loss']:
            return False
        if any(b[k]>a[k]*limit+1.e-7 for k,limit in gate.items() if k not in ('fit','held')):
            return False
    return True


def choose(scores):
    return min(range(len(scores)),key=lambda i:scores[i]['fit']['loss'])


def region(view,zone,opt=OPT):
    from .sub_labial import origin
    mid,px=origin(view)
    x,y,rx,ry,_,_=opt['zones'][zone]['limits']
    border=np.array([rx,ry])+opt['pad']
    centre=mid+np.array([x,y])*px
    shape=view['rgb'].shape[1::-1]
    a,b=np.maximum(0,np.floor(centre-border*px).astype(int))
    c,d=np.minimum(shape,np.ceil(centre+border*px).astype(int))
    y,x=np.mgrid[b:d,a:c]
    w=domain((np.stack([x,y],axis=-1)-mid)/px,zone,opt)
    cell=max(4,int(round(7*px)))
    h=((x//cell+3*(y//cell))%5)==1
    return [int(i) for i in [a,b,c,d]],w,h,px


def variants(src,lab,view,zone,opt=OPT):
    from .facial_fibres import store
    from .camera import Camera
    from .whorl_fit import data
    from .sub_labial import origin
    p,r,c=data(src)
    camera=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    centre,px=origin(view)
    w=support((camera.project(p)-.5-centre)/px,p,c,zone,opt)
    if np.sum(w>0)<12:
        raise ValueError('Unresolved highlight population')
    lab.mkdir(exist_ok=True,parents=True)
    path=lab/'influence.npy'
    if not path.is_file():
        np.save(path,w)
    if not np.array_equal(w,np.load(path)):
        raise ValueError('Highlight population changed')
    mask=dict(file=path.relative_to(CP).as_posix(),sha=digest(path),active=int(np.sum(w>0)))
    rows=[]
    for i,params in enumerate(opt['trials']):
        radii=calibre(r,w,params[0],opt)
        meta=store(lab/'guides',i,'beard',p,radii,c,p[:,0],dict(controls=params[:1]))
        rows.append(dict(params=params,field=mask,groom=meta))
    return rows


def probe(src,lab,view,zone,trials,stage,opt=OPT):
    from .runtime import blender
    from .pigment_delta import resized
    from .waterline import border
    from .optical_series import check
    setting=opt[stage]
    original=list(view['rgb'].shape[1::-1])
    target=original
    if 'edge' in setting:
        target=[round(length*setting['edge']/max(original)) for length in original]
    local=region(view,zone,opt)[0]
    box=resized(local,original,target)
    source=src/'portrait.blend'
    spec=dict(resolution=target,original=original,model=digest(source),trials=trials,
            zone=zone,style={k:opt[k] for k in ('pigment','random')},box=box,rect=local,
            method=digest(ROOT/'scripts/probe_shaft_sheen.py'),border=border(box,target),
            samples=setting['samples'],seed=setting['seed'])
    target=lab/stage
    doc=target/'plan.json'
    if not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Changed scattering request')
    if not (target/'series.json').exists():
        blender('Hair reflections '+stage,'probe_shaft_sheen',target,file=source,log=target/'cycles.log')
    rows=read(target/'series.json')
    if not check(target,rows):
        raise ValueError('Inconsistent sampling backend')
    for trial,item in zip(trials,rows,strict=True):
        info=item['geometry']
        if (info['settings']!=trial['params'] or info['groom']['sha']!=trial['groom']['sha']
             or info['mask']!=trial['field']['sha'] or info['groom']['root_error_mm']>.0002):
            raise ValueError('Unconfirmed fibre treatment')
    return target


def measure(view,folder,opt=OPT):
    from .feedback import load_rgb
    from .transport import LUMA
    record=read(folder/'plan.json')
    (a,b,c,d),w,h,px=region(view,record['zone'],opt)
    goal=view['rgb'][b:d,a:c].astype('f')/255.@LUMA
    return [score(goal,load_rgb(folder/f'{i:03d}.png',record['original'])[b:d,a:c]@LUMA,w,h,px)
            for i in range(len(record['trials']))]


def study(src,lab,view,zone,opt=OPT,trials=None):
    if trials is None:
        trials=variants(src,lab,view,zone,opt)
    def run(stage,items):
        folder=probe(src,lab,view,zone,items,stage,opt)
        scores=measure(view,folder,opt)
        i=choose(scores)
        result=dict(scores=scores,index=i,accepted=better(scores[0],scores[i],opt),
                   sha=digest(folder/'series.json'),plan=digest(folder/'plan.json'))
        write(lab/(stage+'.json'),result)
        print(stage,i,result['accepted'],
              np.round([[r['fit']['loss'],r['held']['loss'],r['held']['light_power']] for r in scores],6),flush=True)
        return result
    selected=run('screen',trials)
    i=selected['index']
    result=dict(source=digest(src/'portrait.blend'),zone=zone,choice=i,
               trial=trials[i],accepted=False,screen=digest(lab/'screen.json'))
    if i:
        confirmed=run('verification',[trials[0],trials[i]])
        result['verification']=digest(lab/'verification.json')
        if selected['accepted'] and confirmed['accepted']:
            large=run('large',[trials[0],trials[i]])
            result.update(large=digest(lab/'large.json'),accepted=large['accepted'])
    write(lab/'decision.json',result)
    return result
