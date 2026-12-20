"""Estimate excess brightness along a wet lid rim and its surrounding tissue responses."""
import numpy as np
from .common import read,write,digest,CP,ROOT
from .feedback import WORK,load_rgb
from .regions import curve
from .transport import LUMA
from .raster import sample

OPT=read(ROOT/'configs/waterline.json')


def weights(d):
    return .083+1.137*np.exp(-((d-2.5)/3.9)**2)+.49*np.exp(-((d+3.1)/5.91)**2)


def lines(landmarks,scale,opt=OPT):
    rim=np.asarray(landmarks,float)
    arc=rim[[0,13,12,11,10,9,8,7]]
    if np.median(np.diff(arc[:,0]))<=0. or np.ptp(arc[:,0])<49.*scale:
        raise ValueError('No reliable lower lid')
    points=curve(arc,126,False)[5:-5]
    dx=np.gradient(points,axis=0)
    n=dx[:,::-1]*np.array([-1.,1.])
    n/=np.maximum(.0001,np.linalg.norm(n,axis=1,keepdims=True))
    d=np.linspace(-15.,15.,61)
    coords=points[:,None,:]+n[:,None,:]*(d[None,:,None]*scale)
    t=np.linspace(0.,1.,len(points))
    w=(.22+.78*np.sin(np.pi*t)**.52)[:,None]*weights(d)
    hold=np.arange(len(points))//opt['hold_width']%5==3
    return dict(coords=coords,d=d,w=w,held=hold)


def window(arcs,scale,size,opt=OPT):
    xy=np.concatenate(arcs)
    a=np.maximum(0,np.floor(xy.min(0)-opt['padding']*scale)).astype('i')
    b=np.minimum(size,np.ceil(xy.max(0)+opt['padding']*scale)).astype('i')
    return np.r_[a,b].tolist()


def rating(reference,image,d,w,keep):
    v=w*keep[:,None]
    residual=image-reference
    luminance=residual@LUMA
    def metric(field,zone):
        return float(np.average(abs(field),weights=v*zone))
    edge=metric(luminance,(d>.0)&(d<5.57))
    inner=metric(luminance,d<-.75)
    outer=metric(luminance,d>6.)
    profile=metric(luminance,np.ones_like(d))
    tint=metric(abs(residual-luminance[...,None]).mean(2),np.ones_like(d))
    # Separate a narrow bright band from broad skin tone and from the
    # intensity of the globe, using both sides of the tissue transition.
    contrast=luminance[:,(d>=1.)&(d<=4.)].mean(1)-.5*(
        luminance[:,(d<-2.)&(d>-6.)].mean(1)+luminance[:,(d>7.)&(d<11.)].mean(1))
    excess=float(np.average(abs(contrast),weights=v.sum(1)))
    score=profile+.34*tint+.53*excess+.64*edge+.23*inner+.15*outer
    return dict(loss=score,edge=edge,inner=inner,outer=outer,excess=excess,tint=tint)


def capture(parent,folder,view,opt=OPT):
    from .runtime import blender
    lid=view['ann']['eyelids']
    size=list(view['rgb'].shape[1::-1])
    px=view['row']['face_width_px']/710.
    folder.mkdir(exist_ok=True,parents=True)
    rect=window(lid,px,size,opt)
    plan=folder/'study.json'
    spec=dict(scene=digest(parent/'portrait.blend'),box=rect,size=size,settings=opt,source=parent.name)
    if plan.exists() and spec!=read(plan):
        raise ValueError('Changed wet eyelid')
    write(plan,spec)
    if not (folder/'exposures.json').exists():
        blender('Waterline transfer','probe_waterline',folder,file=parent/'portrait.blend',log=folder/'cycles.log')
    items=read(folder/'exposures.json')
    if len(items)!=len(opt['steps']):
        raise ValueError('Incomplete exposure series')
    path=[folder/f'{i:02d}.png' for i in range(len(items))]
    if any(item['plan']!=digest(plan) or item['sha']!=digest(png) for item,png in zip(items,path)):
        raise ValueError('Corrupt eyelid probe')
    return path


def read_lids(view,opt=OPT):
    px=view['row']['face_width_px']/710.
    layout=[lines(a,px,opt) for a in view['ann']['eyelids']]
    arc=np.concatenate([data['coords'] for data in layout])
    target=sample(view['rgb'].astype('f')/255.,arc)
    d=layout[0]['d']
    w=np.vstack([r['w'] for r in layout])
    hold=np.concatenate([r['held'] for r in layout])
    def judge(img):
        rgb=sample(load_rgb(img,view['rgb'].shape[1::-1]),arc)
        zones=np.arange(len(arc))<len(arc)//2
        return {key:rating(target,rgb,d,w,keep) for key,keep in
                 [('fit',~hold),('held',hold),('R',zones),('L',~zones)]}
    return judge


def diagnosis(parent,folder,view,opt=OPT):
    series=capture(parent,folder,view,opt)
    judge=read_lids(view,opt)
    res=[]
    for i,img in enumerate(series):
        row=judge(img)
        print('Water',i,*[round(row[k][f],5) for k in ['fit','held'] for f in ['loss','edge','excess','inner']],flush=True)
        res.append(row)
    write(folder/'measurements.json',res)
    return res


CONTROL=read(ROOT/'configs/limbal-transfer.json')


def border(box,size):
    x,y,b,r=box
    w,h=size
    if not (0<=x<b<=w and 0<=y<r<=h):
        raise ValueError('Lid footprint outside frame')
    return [x/w,b/w,1.-r/h,1.-y/h]


def paired(items):
    names={row.get('device') for row in items}
    if not names or names-{'GPU','CPU'}:
        raise ValueError('Incomplete lid exposure device stamp')
    return len(names)==1


def footprint(parent,lab,view,opt=CONTROL):
    from .runtime import blender
    dst=lab/'rays'
    dst.mkdir(exist_ok=True,parents=True)
    frame=list(view['rgb'].shape[1::-1])
    box=window(view['ann']['eyelids'],view['row']['face_width_px']/710.,frame)
    data=dict(sha=digest(parent/'portrait.blend'),options=opt['footprint'],
              window=border(box,frame),source=parent.name)
    doc=dst/'source.json'
    if doc.exists() and read(doc)!=data:
        raise ValueError('Lid footprint source changed')
    write(doc,data)
    receipt=dst/'valid.json'
    if not receipt.exists():
        blender('Lower tarsus mapping','probe_lid_rays',dst,file=parent/'portrait.blend',log=dst/'rays.log')
    proof=read(receipt)
    if (proof['source']!=digest(doc) or set(proof['files'])!={'bare','visible','control'}
            or any(digest(dst/(k+'.exr'))!=stamp for k,stamp in proof['files'].items())):
        raise ValueError('Bad mapping on lid')
    return dst


def field(parent,opt=CONTROL):
    """Twelve UV signals for the two actual lower ridges and the arclength moments."""
    from scipy.spatial import cKDTree
    from .lid_margin import masks
    from .generate_textures import load_level
    v=load_level(0,1)[0]+np.load(parent/'delta.npy')
    arcs=[curve(v[k:k+21],1280,False) for k in (1507,3721)]
    indices=[cKDTree(arc) for arc in arcs]
    evaluate=masks(parent)
    def sites(xyz):
        weights=evaluate(xyz)
        q=np.zeros_like(weights)
        for i,tree in enumerate(indices):
            k=i*6
            d,j=tree.query(xyz)
            t=j/(len(arcs[i])-1)
            local=weights[:,k+3:k+6].copy()
            # The original map partitions wet tissue and the exposed lash bed.
            # Roll off the last group before it reaches the infraorbital fold.
            local[:,2]*=np.exp(-((d/opt['mm_width'])**4))
            local[:,0]*=1.127
            local[:,1]*=1.368
            local/=np.maximum(1.,local.sum(1,keepdims=True))
            q[:,k:k+3]=local
            q[:,k+3:k+6]=local*t[:,None]
        return q
    return sites


def expand(moments):
    m=np.asarray(moments).reshape(len(moments),2,6)
    a=m[:,:,:3]
    t=np.clip(m[:,:,3:].sum(2)/np.maximum(.0000001,a.sum(2)),0.,1.)
    b=np.stack([(1.-t)**3,3*t*(1.-t)**2,3*t*t*(1.-t),t**3],axis=-1)
    return (b[:,:,:,None]*a[:,:,None,:]).reshape(len(moments),-1)


def estimate(m,jac,weight,desired,opt=CONTROL):
    """Small robust bounded inverse of four measured, spatially varying responses."""
    from scipy.optimize import lsq_linear
    from .lid_margin import design
    target=desired.astype('d')
    A=design(jac,m).astype('d')
    prior=np.tile(np.asarray(opt['prior']),(8,1)).ravel()
    cap=np.tile(np.asarray(opt['caps']),24)
    x=prior.copy()
    ridge=np.tile(np.asarray(opt['smooth']),24)*max(1.,weight.sum()/(2*opt['folds']))
    # Penalise large differences on neighbouring segments of each individual lid.
    D=np.diff(np.eye(len(x)).reshape(2,4,3,4,-1),axis=1).reshape(-1,len(x))
    penalty=np.diag(ridge)+.64*D.T@(np.tile(ridge[:12],6)[:,None]*D)
    for _ in range(opt['step']):
        err=(A@x).reshape(-1,3)-target
        robust=weight/np.sqrt(1.+np.mean(err**2,1)/(opt['huber']**2))
        AT=A.T*np.repeat(robust,3)
        L=np.linalg.cholesky(AT@A+penalty)
        b=np.linalg.solve(L,AT@target.ravel()+ridge*prior)
        x=lsq_linear(L.T,b,bounds=(0.,cap),method='bvls',tol=1.e-9).x
    return np.clip(x,0.,cap).reshape(24,4)


def update(m,coeff,base):
    from .regions import srgb,linear
    gain=m@coeff
    alb=srgb(linear(base['albedo'])*(1.-gain[:,:1]))
    result=dict(albedo=alb)
    for i,key in enumerate(('specular','subsurface','roughness'),1):
        src=base[key]
        c=src*(1.+(1. if i==3 else -1.)*gain[:,i])
        result[key]=np.clip(c,np.minimum(src,.051),np.maximum(.847,src))
    return result


def admissible(a,b,metrics=None,opt=CONTROL):
    p=opt['gate']
    v,w=a['held'],b['held']
    ok=(all(w[k]<p[k]*v[k] for k in ['loss','edge','excess'])
        and w['outer']<v['outer']*p['outside'] and w['inner']<v['inner']*p['outside']
        and b['fit']['loss']<a['fit']['loss']*p['mean']
        and all(b[k]['loss']<a[k]['loss']*p['both'] for k in ['R','L']))
    if metrics is not None:
        x,y=metrics['regional'][:,0]
        ok=(ok and y<x*p['eye'] and metrics['dino'][1]<metrics['dino'][0]*p['dino']
            and metrics['aligned'][1]>metrics['aligned'][0]-p['aligned'])
    return bool(ok)


class WeakEvidence(ValueError):
    pass


def readings(parent,lab,view,opt=CONTROL):
    import os
    exposures=capture(parent,lab,view)
    if not paired(read(lab/'exposures.json')):
        device=os.environ.get('PORTRAIT_DEVICE')
        try:
            os.environ['PORTRAIT_DEVICE']='CPU'
            exposures=capture(parent,lab/'cpu',view)
            if not paired(read(lab/'cpu/exposures.json')):
                raise ValueError('Different devices in the lid response measurement')
        finally:
            if device is None:
                del os.environ['PORTRAIT_DEVICE']
            else:
                os.environ['PORTRAIT_DEVICE']=device
    if not (exposures[0].parent/'measurements.json').exists():
        diagnosis(parent,exposures[0].parent,view)
    return exposures


def sample_lid(parent,lab,view,opt=CONTROL):
    from . import lid_margin,ray_map
    from .common import CONFIG
    from scipy.spatial import cKDTree
    controls=readings(parent,lab,view,opt)
    for i,idx in enumerate(opt['columns']):
        change=OPT['steps'][idx]
        if len(change)!=1 or not np.isclose(list(change.values())[0]-1.,opt['filters'][i]):
            raise ValueError('Unregistered tissue exposure step')
    mapper=footprint(parent,lab,view,opt)
    high=CP/read(parent/'params.json')['material']['bake_dir']
    with np.load(high/'registered.npz') as f:
        v=np.load(high/'portrait_sculpt.npy')
        y,x,u,trust,shape=lid_margin.screen_masks(v,f['q'],f['uv'],field(parent,opt),mapper,CONFIG['textures']['size'])
    m=expand(u)
    pos=(np.c_[x,y]+.5)*np.array(view['rgb'].shape[1::-1])/np.array(shape[::-1])-.5
    scale=view['row']['face_width_px']/710.
    curves=[lines(a,scale) for a in view['ann']['eyelids']]
    line=np.vstack([r['coords'][:,30] for r in curves])
    dist,idx=cKDTree(line).query(pos)
    d=dist*np.sign(pos[:,1]-line[idx,1])/scale
    held=np.concatenate([r['held'] for r in curves])[idx]
    cover=ray_map.exposure(mapper,'visible')[y,x,2]
    w=weights(d)*trust*m.sum(1)*(.32+.68*cover)*np.exp(-((np.maximum(0.,-d)/1.91)**2))
    target=sample(view['rgb'].astype('f')/255.,pos)
    base=sample(load_rgb(controls[0]),pos)
    steps=np.stack([sample(load_rgb(controls[k]),pos) for k in opt['columns']],axis=-1)
    jac=(steps-base[:,:,None])/np.abs(opt['filters'])
    if np.minimum((w*held).sum(),(w*~held).sum())<opt['min_support']:
        raise WeakEvidence('Too few direct views on the tarsal edge')
    theta=estimate(m,jac,w*~held,target-base,opt)
    change=np.einsum('iks,is->ik',jac,m@theta)
    report=[]
    for scale in [0.,*opt['domain']]:
        rgb=base+scale*change
        report.append(dict(gain=scale,training=lid_margin.measure(rgb,target,w*~held),
                           held=lid_margin.measure(rgb,target,w*held)))
    np.savez_compressed(lab/'measurements.npz',xy=pos,d=d,w=w,held=held,theta=theta,m=m,jac=jac)
    data=dict(coefficients=theta,forecast=report,hold=w[held].sum(),support=w.sum(),
              density=m.T@w,source=parent.name,exposures=digest(controls[0].parent/'exposures.json'),
              rays=digest(mapper/'valid.json'),control=opt)
    write(lab/'response.json',data)
    return report


MAPS=['albedo','roughness','subsurface','specular']


def exposure_series(parent,lab,view,opt=CONTROL):
    from .surface_atlas import process
    from .lid_margin import locality
    basis=lab/'response.json'
    if not basis.is_file():
        sample_lid(parent,lab,view,opt)
    report=read(basis)
    if report['control']!=opt or report['source']!=parent.name:
        raise ValueError('Stale response field on the eyelids')
    coeff=np.array(report['coefficients'])
    high=CP/read(parent/'params.json')['material']['bake_dir']
    fn=field(parent,opt)
    dst=lab/'tissue'
    dst.mkdir(exist_ok=True)
    records=[dict(gain=0.,files={})]
    for i,a in enumerate(opt['domain'],1):
        path=dst/f'{i:02d}'
        doc=path/'receipt.json'
        if not doc.is_file():
            path.mkdir(exist_ok=True)
            def change(x,base):
                return update(expand(fn(x)),a*coeff,base)
            result=process(parent,path,high,locality,change)
            evidence={k:digest(path/(k+'.png')) for k in MAPS}
            write(doc,dict(gain=a,files=evidence,atlas=result,base=digest(basis)))
        item=read(doc)
        if (item['gain']!=a or item['base']!=digest(basis) or any(
                digest(path/(k+'.png'))!=item['files'][k] for k in MAPS)):
            raise ValueError('Changed tarsal colour response')
        records.append(item)
    source=read(lab/'study.json')
    proof=dict(scene=source['scene'],steps=records,box=source['box'],size=source['size'],
               seed=opt['test_seed'],samples=opt['test_samples'])
    request=dst/'plan.json'
    if request.is_file() and read(request)!=proof:
        raise ValueError('Changed eyelid experiment')
    write(request,proof)
    return dst


def assessment(parent,lab,view,opt=CONTROL):
    import os,shutil
    from .runtime import blender
    path=exposure_series(parent,lab,view,opt)
    def collect(dst):
        if not (dst/'captured.json').is_file():
            blender('Lid calibration','probe_tarsus',dst,file=parent/'portrait.blend',log=dst/'cycles.log')
        return read(dst/'captured.json')
    rows=collect(path)
    if not paired(rows):
        retry=path/'cpu'
        retry.mkdir(exist_ok=True)
        for i in range(1,len(rows)):
            local=f'{i:02d}'
            shutil.copytree(path/local,retry/local,dirs_exist_ok=True)
        shutil.copyfile(path/'plan.json',retry/'plan.json')
        device=os.environ.get('PORTRAIT_DEVICE')
        try:
            os.environ['PORTRAIT_DEVICE']='CPU'
            rows=collect(retry)
        finally:
            if device is None:
                del os.environ['PORTRAIT_DEVICE']
            else:
                os.environ['PORTRAIT_DEVICE']=device
        if not paired(rows):
            raise ValueError('Mixed eyelid exposure series')
        path=retry
    judge=read_lids(view)
    measurements=[]
    if len(rows)!=len(opt['domain'])+1:
        raise ValueError('Missing skin variants')
    for i,record in enumerate(rows):
        test=path/f'{i:02d}.png'
        if record['plan']!=digest(path/'plan.json') or record['sha']!=digest(test) or record['index']!=i:
            raise ValueError('Changed tissue test')
        m=judge(test)
        print('Tarsus',i,*[round(m[k][v],5) for k in ['fit','held'] for v in ['loss','edge','excess','outer']],flush=True)
        measurements.append(m)
    # Select using the training arcs only. Do not search for another variant
    # if the winning dose fails on the held-out arc segments.
    pick=min(range(len(measurements)),key=lambda i:measurements[i]['fit']['loss'])
    ok=bool(pick and admissible(measurements[0],measurements[pick],None,opt))
    result=dict(choice=pick,approved=ok,device=rows[0]['device'],source=parent.name,
                receipt=digest(path/'captured.json'),measured=measurements)
    write(lab/'judgement.json',result)
    return result


def compatible(src,parent):
    def source(path):
        cfg=read(path/'params.json')
        geometry=cfg['optical_scene'].get('detailed',{})
        geometry.pop('angular',None)
        geometry.pop('use_light_tree',None)
        return {key:cfg.get(key) for key in ('camera','material','eyes','glasses','groom','hair_variant','optical_scene')}
    return (source(src)==source(parent) and all(digest(src/x)==digest(parent/x)
            for x in [k+'.png' for k in MAPS]+['delta.npy','bindings.npz','optics.npz']))


def proposal(parent,folder,cfg,view):
    """Measure the wet film and four separate skin responses on both lower lids. Solve a bounded field along the two physical lash insertions. Transfer across relighting only for identical tissues, optics and hair. The tear geometry remains intact."""
    import shutil
    src=WORK/read(WORK/'whorl_fit.json')['best']
    if not compatible(src,parent):
        src=parent
    root=folder/'waterline'
    outcome=assessment(src,root,view)
    if not outcome['approved']:
        raise WeakEvidence('The tarsal test failed on reserved lid sections')
    use=root/'tissue'/('%02d'%outcome['choice'])
    for k in MAPS:
        shutil.copyfile(use/(k+'.png'),folder/(k+'.png'))
    cfg['quality']=CONTROL['confirm_samples']
    return dict(measurement=src.name,field=digest(root/'response.json'),receipt=read(use/'receipt.json'),
                confirmation=outcome,controls=CONTROL,experiments=OPT)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    judge=read_lids(selected()[0])
    a,b=[judge(p/'matched.png') for p in (parent,folder)]
    info=consistency(parent,folder,before,after,['eyes','periocular','skin'])
    return admissible(a,b,info),dict(old=a,new=b,**info)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .analyze_photos import selected
    parent=WORK/read(WORK/'flanks.json')['best']
    ann=selected()[0].get('ann') or {}
    ok=(len(ann.get('eyelids',[]))==2 and (parent/'optics.npz').exists() and
         read(parent/'params.json').get('optical_scene',{}).get('meniscus'))
    search(sys.modules[__name__],'flanks','waterline','p143_waterline',
           'front eye bare_eye face bare_face left45','' if ok else 'Missing fitted lid lines or film',
           errors=(WeakEvidence,))
