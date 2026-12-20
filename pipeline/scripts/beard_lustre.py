"""Measure pale facial hair by region and correct overexposure of individual curved shafts."""
import numpy as np
from .common import CP,ROOT,read,write,digest

WORK=CP/'feedback'
OPT=read(ROOT/'configs/beard-lustre.json')


def band(y,w,px,opt=OPT):
    from .regions import blur
    radius=opt['sigma']*px
    return (y-blur(y*w,radius)/np.maximum(blur(w,radius),1.e-6))*(w>0)


def distribution(image,mask,px,opt=OPT):
    """Measure the tails of both bright and dark strokes within a single split."""
    w=mask.astype('f')
    y=band(image,w,px,opt)[w>.473]
    if len(y)<120 or not np.isfinite(y).all():
        raise ValueError('Insufficient beard detail for a tail distribution')
    return dict(bright=float(np.mean(y>opt['limit'])),positive=np.percentile(y,opt['percentiles']).tolist(),
                negative=np.percentile(-y,opt['percentiles']).tolist(),sites=len(y))


def error(ref,img):
    def distance(key):
        z=abs(np.asarray(ref[key])-img[key])
        return np.average(z,weights=[.09,.25,.38,.21,.07])
    return float(.72*distance('positive')+.28*distance('negative')+2.05*abs(ref['bright']-img['bright']))


def excess(ref,img,opt=OPT):
    sample=1./img['sites']
    return bool(img['positive'][-2]>ref['positive'][-2]+opt['flare'] or
           img['bright']>opt['over_count']*ref['bright']+3*sample or
           img['positive'][-1]>ref['positive'][-1]+opt['flare']+opt['peak_reserve'])


def support(xy,photo,flash,w,px):
    """Estimate a highlight from a 1 px wide track and the same fibre in a test render."""
    from .raster import sample
    from .regions import smooth
    tangent=np.gradient(xy,axis=1)
    cross=np.stack([-tangent[...,1],tangent[...,0]],axis=-1)
    cross/=np.maximum(.00001,np.linalg.norm(cross,axis=-1,keepdims=True))
    positions=[xy+px*k*cross for k in [-.89,-.49,0.,.49,.89]]
    trust=np.minimum.reduce([sample(w,k) for k in positions])
    def high(img):
        positive=np.maximum(0.,band(img,w,px))
        values=np.maximum.reduce([sample(positive,k) for k in positions])
        return np.sqrt((values**2*trust).sum(1)/np.maximum(.01,trust.sum(1)))
    a,b=map(high,[photo,flash])
    return np.clip((a+.013)/(b+.023),0.,1.)*smooth(trust.mean(1)/.38)


def return_light(r,c,w,light,observed,values):
    right,left,chin,width,below,correct=values
    if (np.min(r)<=0. or not np.isfinite(r).all() or
        not 1<=width<=1.77 or not 1<=below<=1.77 or
        not all(0.<=a<=1. for a in (right,left,chin,correct)) or
        not all(np.all((a>=0)&(a<=1)) for a in [c,light,observed]) or
        not np.all(w.sum(0)<=1.00001) or np.any(w<0.)):
        raise ValueError('Unsupported shaft return')
    v=np.clip((light-.035)/.74,0.,1.)
    gain=(1.-correct*(1.-observed))
    # Area and pigment interact nonlinearly. Gradually ease the correction
    # for a return that is already hidden by other hairs or silhouette.
    fraction=v*np.sqrt(gain)*(right*w[1]+left*w[2]+chin*w[4])
    radius=r*(1.+((width-1.)*(1.-w[4])+(below-1.)*w[4])[:,None]*fraction[:,None])
    return np.minimum(radius,np.maximum(r,.0749)),np.minimum(1.,c+fraction*(1.-c))


def choose(rows):
    eligible=[i for i,r in enumerate(rows) if not r['fit']['overshot']]
    return min(eligible,key=lambda j:rows[j]['fit']['score'],default=0)


def safe(a,b,opt=OPT):
    return all(not b[k]['overshot'] and b[k]['score']<a[k]['score']*factor for k,factor in
               zip(['fit','held'],opt['cost_gain'],strict=True))


def records(src,lab,view,opt=OPT):
    from . import follicular as f,beard_cut
    from .feedback import load_rgb
    from .optical_series import check
    from .camera import Camera
    from .transport import LUMA
    ctx=beard_cut.context(src,view)
    rect,fields,held,px=beard_cut.domain(view)
    photo=view['rgb']
    a,b,c,d=rect
    chart=WORK/'p162_follicular/fibres/chart'
    if (chart/'cpu/series.json').exists():
        chart=chart/'cpu'
    param=read(chart/'plan.json')
    if (param['box']!=rect or param['model']!=digest(src/'portrait.blend') or
        not check(chart,read(chart/'series.json'))):
        raise ValueError('A different beard calibration is required')
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    xy=cam.project(ctx['p'])-.5-rect[:2]
    bright=load_rgb(chart/'002.png')[b:d,a:c]@LUMA
    local=photo[b:d,a:c].astype('f')/255.@LUMA
    weight=(~held)*sum(fields.values())
    balance=support(xy,local,bright,weight,px)
    original=read(src/'params.json')['optical_scene']['filament']['beard']
    settings=dict(f.FIBRES,patterns=[f.FIBRES['patterns'][0],opt['trim']])
    p,r,col,trim=f.hairs(ctx,1,settings)
    bank=[]
    for i,pattern in enumerate(opt['presets']):
        if i:
            q=p
            rad,tone=return_light(r,col,ctx['weights'],ctx['light'],balance,pattern)
            info=dict(trim,controls=[i],max_width_mm=rad.max(),silver=int((tone-col>.06).sum()),
                      return_limited=int(((tone-col>.06)&(balance<.81)).sum()))
            material=opt['glints']
        else:
            q,rad,tone,info=f.hairs(ctx,0,settings)
            material={k:original[k] for k in ['pigment','scatter']}
        file=lab/'groom'/f'{i:02d}.npz'
        file.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(file,p=q.astype('f'),r=rad.astype('f'),c=tone.astype('f'))
        bank.append(dict(file=str(file.relative_to(CP)),sha=digest(file),info=info,material=material))
    return bank


def capture(src,lab,view,opt=OPT):
    from .optical_series import series
    from .beard_cut import domain
    bank=records(src,lab,view,opt)
    chart=series(src,lab/'chart',view,'follicular',{},bank,domain(view)[0],opt['seed'],opt['probe_samples'])
    return dict(source=src.name,path=chart,seed=opt['seed'],stamp=digest(chart/'series.json'),
                backend=read(chart/'series.json')[0]['device'],bank=bank)


def score(photo,current,fields,held,px,opt=OPT):
    from .follicular import compare
    from .transport import LUMA
    terms=compare(photo,current,sum(fields.values()),held,px)
    for part,m in [('fit',~held),('held',held)]:
        result={}
        for region in ('wing_R','wing_L','chin'):
            w=m*fields[region]
            ref=distribution(photo@LUMA,w,px,opt)
            val=distribution(current@LUMA,w,px,opt)
            result[region]=dict(target=ref,rendered=val,cost=error(ref,val),overshot=excess(ref,val,opt))
        distance=np.average([v['cost'] for v in result.values()],weights=[.32,.32,.36])
        terms[part].update(segments=result,overshot=any(v['overshot'] for v in result.values()),
            tail=distance,score=terms[part]['loss']+.38*distance)
    return terms


def activation(src,parent,folder,view,opt=OPT):
    from . import follicular as f,beard_cut,ray_map
    from .gloss import common_capture,fingerprint
    from .feedback import load_rgb
    from .regions import smooth
    from .camera import Camera
    from .whorl_fit import data
    from .optical_series import check
    series=capture(src,folder/'strips',view,opt)
    earlier=WORK/'p162_follicular'
    rays=earlier/'rays'
    old=read(src/'params.json')
    new=read(parent/'params.json')
    if (old['light']!=new['light'] or old['camera']!=new['camera'] or
        old['optical_scene']['filament']['beard']!=new['optical_scene']['filament']['beard'] or
        digest(src/'roughness.png')!=digest(parent/'roughness.png') or
        not all(np.allclose(u,v,atol=.000001) for u,v in zip(data(src),data(parent),strict=True))):
        raise f.Missing('Changed beard, light or material after metering')
    record=ray_map.install(parent,folder,rays)
    common_capture(record,fingerprint(parent))
    rect,fields,held,px=beard_cut.domain(view)
    a,b,x,y=rect
    box=np.s_[b:y,a:x]
    target=view['rgb'][box].astype('f')/255.
    def image(path,i):
        return load_rgb(path/f'{i:03d}.png')[box]
    probe=earlier/'meter'
    if (probe/'cpu/series.json').exists():
        probe=probe/'cpu'
    plan=read(probe/'plan.json')
    if (plan['model']!=digest(src/'portrait.blend') or plan['box']!=rect or
        plan['trials']!=f.schedule() or not check(probe,read(probe/'series.json'))):
        raise ValueError('Material probes do not match')
    jac,nonlin=f.sensitivity(np.stack([image(probe,i) for i in range(len(plan['trials']))]))
    with np.load(rays/'visibility.npz') as z:
        trust=z['surface'][box]*z['fibre'][box]
    confidence=smooth((trust-.21)/.65)/np.hypot(1.,nonlin/.009)
    confidence*=smooth((np.linalg.norm(jac[:,:,:,:3],axis=(2,3))-.021)/.111)
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    p=data(parent)[0]
    uv=cam.project(p[:,1])-.5-rect[:2]
    kernel=f.locality(uv[p[:,0,2]>25.],sum(fields.values()),px)
    # Fit a low frequency skin correction per lighting hypothesis. Training
    # and spatially disjoint validation use the same support for every exposure.
    rows=[]
    changes=[]
    for i,entry in enumerate(series['bank']):
        img=image(series['path'],i)
        if i:
            delta,info=f.estimate(target,img,jac,kernel,confidence*(~held),px)
            delta*=opt['undercoat']
            result=np.clip(img+np.einsum('hwck,hwk->hwc',jac,delta),0.,1.)
        else:
            delta,info,result=None,None,img
        row=score(target,result,fields,held,px,opt)
        row.update(transfer=info,entry=entry)
        rows.append(row)
        changes.append(delta)
        print('Lustre',i,*[(round(q['score'],6),q['overshot']) for q in [row['fit'],row['held']]],flush=True)
    chosen=choose(rows)
    passed=bool(chosen and safe(rows[0],rows[chosen],opt) and f.acceptable(rows[0],rows[chosen]))
    proof=dict(calibrated_on=src.name,active=parent.name,rows=rows,choice=chosen,passed=passed,
               profiles=opt,exposures=series['stamp'],skin=digest(probe/'series.json'))
    write(folder/'optical.json',proof)
    if not passed:
        raise f.Missing('Optical and skin controls did not agree in validation')
    np.save(folder/'correction.npy',changes[chosen])
    return proof


def proposal(parent,folder,cfg,view):
    """Calibrate bright whiskers separately on either side of the mouth and on the chin. Limit each highlight by the measured photographic response along the shaft. Guard against losing dark hairs and creating isolated white strokes. Test a separate exposure of the whole face."""
    from . import beard_cut,follicular
    src=WORK/read(WORK/'beard_cut.json')['best']
    proof=activation(src,parent,folder,view)
    k=proof['choice']
    optics=proof['rows'][k]['entry']
    beard_cut.persist(folder,cfg,optics)
    cfg['optical_scene']['filament']['beard'].update(optics['material'])
    maps=follicular.transfer(parent,folder,view,cfg,np.load(folder/'correction.npy'))
    cfg.update(native=dict(follicular=dict(optics=optics,layers=maps)),quality=OPT['samples'])
    return dict(experiment=digest(folder/'optical.json'),choice=k,entry=optics,uv=maps)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .beard_cut import domain
    from .feedback import load_rgb
    from .complexion import consistency
    from .follicular import acceptable
    view=selected()[0]
    (x,y,r,b),fields,held,px=domain(view)
    photo=view['rgb'][y:b,x:r].astype('f')/255.
    a,z=[score(photo,load_rgb(src/'matched.png')[y:b,x:r],fields,held,px) for src in (parent,folder)]
    edit=read(folder/'fibres.json')
    cfg=read(folder/'params.json')['native']['follicular']['optics']
    signals=consistency(parent,folder,before,after,['beard','lips','skin','head'])
    g=OPT['limits']
    ok=(safe(a,z) and acceptable(a,z) and edit['root_error_mm']<.00017
        and edit['sha']==cfg['sha'] and edit['roots']==cfg['info']['roots'] and
        signals['dino'][1]<signals['dino'][0]*g['dino'] and
        signals['aligned'][1]>signals['aligned'][0]-g['aligned'] and
        signals['regional'][1,0]<signals['regional'][0,0]*g['beard'] and
        signals['delta_e'][1,0]<signals['delta_e'][0,0]+g['color'])
    return bool(ok),dict(before=a,after=z,edit=edit,**signals)


if __name__=='__main__':
    from .revision import search
    from .follicular import Missing
    from .beard_cut import InsufficientSupport
    initial=read(WORK/'follicular.json')
    ready=(initial['best']==initial['initial'] and (WORK/'p162_follicular/fibres/chart/series.json').exists())
    search('brow_scatter','beard_lustre','p164_lustre',proposal,criterion,
        'front left45 right45 face bare_face eye',
        '' if ready else 'No rejected beard lighting bracket requiring a correction',
        errors=(Missing,InsufficientSupport))
