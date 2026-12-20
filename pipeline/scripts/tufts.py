"""Test finer siblings on thick, sparsely spaced, optically supported scalp guides."""
import numpy as np
from .common import CP,ROOT,read,write,digest

WORK=CP/'feedback'
OPT=read(ROOT/'configs/tufts.json')


class Insufficient(ValueError):
    pass


def normalized(v):
    return v/np.maximum(1.e-7,np.linalg.norm(v,axis=-1,keepdims=True))


def branch(p,n,rng,opt=OPT):
    """Inferred neighbouring hair. Offset along the surface, new tangent, shorter growth phase."""
    rand=lambda:rng.standard_normal(n.shape)
    tangent=lambda z:z-n*(n*z).sum(1,keepdims=True)
    spacing=rng.uniform(*opt['shaft_separation_mm'],size=(len(n),1))
    offset=normalized(tangent(rand()))*spacing
    reach=rng.uniform(*opt['length'],size=(len(n),1,1))
    t=np.linspace(0.,1.,p.shape[1])[None,:,None]
    slope=tangent(np.clip(rand(),-1.83,1.83))*opt['spread']
    bend=tangent(np.clip(rand(),-2.,2.))*opt['bending']
    length=np.linalg.norm(p[:,0]-p[:,-1],axis=1)[:,None,None]
    shape=(p-p[:,:1])+length*(t*slope[:,None]+4.*t*(1.-t)*bend[:,None])
    return (p[:,:1]+offset[:,None]+reach*shape).astype('f')


def spaced(roots,proposals,threshold):
    from scipy.spatial import cKDTree
    if threshold<=0. or not np.isfinite(proposals).all():
        raise ValueError('Invalid follicle spacing')
    accepted=cKDTree(roots).query(proposals)[0]>=threshold
    index=cKDTree(proposals)
    groups=index.query_ball_tree(index,threshold)
    for j,group in enumerate(groups):
        if accepted[j]:
            for k in group:
                if k>j:
                    accepted[k]=False
    return accepted


def projected_area(p,r):
    return np.sum((r[:,1:]+r[:,:-1])*np.linalg.norm(np.diff(p,axis=1),axis=2))


def mix(p,r,c,data,mode,opt=OPT):
    if mode is None:
        return p,r,c,dict(active=0,initial=len(p),mass_ratio=1.)
    u=np.asarray(mode)
    if (u.shape!=(4,) or not np.isfinite(u).all() or np.any(u<np.asarray(opt['lower'])) or
            np.any(u>np.asarray(opt['upper']))):
        raise ValueError('Invalid tuft parameters')
    density,thin,width,grey=u
    take=data['rank']<density*data['active']
    base=data['ids'][take]
    if not len(base):
        raise Insufficient('No supported secondary roots')
    body=p[base]
    siblings=data['points'][take]
    if len(np.unique(base))!=len(base):
        raise ValueError('Repeated shaft index')
    # Preserve the average projected cross-section. A small finite-width lobe is
    # redistributed between the two curves instead of adding density everywhere.
    v=r.copy()
    v[base]=np.maximum(r[base]*(1.-thin),np.minimum(r[base],opt['minimum_radius_mm']))
    child=width*r[base]*np.linspace(1.,.834,r.shape[1],dtype='f')
    child=np.maximum(child,np.minimum(opt['minimum_radius_mm'],r[base]))
    tone=data['tone'][take]*grey+c[base]*.38
    pigment=np.r_[c,np.clip(tone,0.,1.)].astype('f')
    combined=np.concatenate((p,siblings),axis=0).astype('f')
    radius=np.vstack((v,child)).astype('f')
    ratio=(projected_area(body,v[base])+projected_area(siblings,child))/projected_area(body,r[base])
    return combined,radius,pigment,dict(active=len(base),initial=len(p),mass_ratio=float(ratio))


def score(ctx,image,opt=OPT):
    from .regions import smooth
    from .transport import LUMA
    from .shaft_flow import lines
    from .gloss import mean
    goal=ctx['photo']
    px=ctx['px']
    if goal.shape!=image.shape or not np.isfinite(image).all():
        raise ValueError('Incomplete tuft exposure')
    def part(mask):
        weight=ctx['weight']*mask
        if weight.sum()<100:
            raise Insufficient('No visible scalp in the holdout')
        def describe(img):
            y=img@LUMA
            tones=mean(y,weight,5.71*px)
            smoothed=[mean(y,weight,b*px) if b else y for b in opt['bands']]
            spectrum=[]
            for a,b in zip(smoothed,smoothed[1:]):
                band=a-b
                for v in [np.maximum(band,.0),np.maximum(-band,.0)]:
                    spectrum.append(np.sqrt(np.maximum(.0,mean(v*v,weight,6.83*px))+2.e-6))
            line=lines(y,weight,px)
            hue=np.dstack([mean(c-y,weight,5.71*px) for c in img.transpose(2,0,1)])
            return tones,np.dstack(spectrum),line,hue
        a,b,c,d=describe(goal)
        e,f,g,h=describe(image)
        avg=lambda t:float(np.average(t,weights=weight))
        spectrum=avg(np.mean(abs(b-f),axis=2))
        direction=avg(np.linalg.norm(c[:,:,:2]-g[:,:,:2],axis=2)*smooth(c[:,:,2]/.045))
        tone=avg(abs(a-e))
        hue=avg(np.linalg.norm(d-h,axis=2))
        loss=2.32*spectrum+.21*tone+.017*direction+.091*hue
        return dict(loss=loss,spectrum=spectrum,tone=tone,direction=direction,hue=hue)
    train,held=part(~ctx['held']),part(ctx['held'])
    return dict(fit=train['loss'],held=held['loss'],
             **{k:.53*held[k]+.47*train[k] for k in train if k!='loss'})


def passed(a,b,opt=OPT):
    return all(b[k]<a[k]*opt['guard'][k] for k in ['held','fit','tone','spectrum','direction','hue'])


def domain(view,opt=OPT):
    from .regions import smooth
    from .scalp_colour import support
    from .whisker_field import boundaries
    context=support(view)
    x,y,r,b=context['box']
    u,v=np.meshgrid(np.arange(x,r),np.arange(y,b))
    px=context['px']
    above=(boundaries(view['ann']['hairline'],u)-v)/px
    # Do not calibrate spatial frequencies on a sharp JPEG silhouette edge.
    w=context['weight']*smooth((74.-above)/24.)
    tile=round(px*opt['tile'])
    return dict(context,weight=w,held=(u//tile+2*(v//tile))%5==1)


def registration(src):
    rec=read(src/'params.json')
    field=rec['optical_scene']['filament']['scalp']
    path=CP/field['file']
    if digest(path)!=field['sha']:
        raise ValueError('Unrecorded hair pigment')
    return dict(geometry=digest(src/'delta.npy'),bindings=digest(src/'bindings.npz'),
                colour=field['sha'],hair=rec['hair_variant'],high=rec['material']['bake_dir'])


def guide(src,lab,view,opt=OPT):
    from .regions import smooth
    from .coverage import read_hair
    from .camera import Camera
    from .anchor import Contact,seat,stats
    from .raster import sample
    from .transport import LUMA
    from .gloss import mean
    from .feedback import load_rgb
    from .shaft_flow import lines
    import cv2 as cv
    cfg=read(src/'params.json')
    record=lab/'guides.json'
    file=lab/'growth.npz'
    if record.exists():
        obs=read(record)
        if (obs['source']!=registration(src) or obs['settings']!=opt or obs['sha']!=digest(file) or
                obs['scene']!=digest(src/'matched.png')):
            raise ValueError('Scalp growth prior changed')
        return obs
    target=domain(view,opt)
    lab.mkdir(parents=True,exist_ok=True)
    w=target['weight']*(~target['held'])
    p,r=read_hair(src,'scalp')
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    xy=cam.project(p).mean(1)-np.array(target['box'][:2])-.5
    ids=np.flatnonzero(np.all((xy>1.)&(xy<np.array(w.shape[::-1])-2.),axis=1))
    ids=ids[sample(target['weight'],xy[ids])>.05]
    high=CP/cfg['material']['bake_dir']
    surface=Contact.surface(high)
    normal=surface.distance(p[ids,0])[1]
    point=p[ids,0]
    cosine=(normalized(cam.origin-point)*normal).sum(-1)
    reference=target['photo']@LUMA
    actual=load_rgb(src/'matched.png')[target['area']]@LUMA
    px=target['px']
    def grain(y):
        local=mean(y,w,.65*px)
        return np.sqrt(mean((y-local)**2,w,8.4*px))
    coarse=grain(actual)-grain(reference)
    true=lines(reference,w,px)
    synth=lines(actual,w,px)
    sub=np.linalg.norm(synth[:,:,:2],axis=2)-np.linalg.norm(true[:,:,:2],axis=2)
    excess=smooth((sample(coarse,xy[ids])+.012)/.029)
    stiff=smooth((sample(sub,xy[ids])+.085)/.51)
    thickness=smooth((r[ids,0]-.017)/.03)
    active=sample(target['weight'],xy[ids])*smooth((cosine-.049)/.32)
    saliency=active*(.16+.31*excess+.16*stiff+.37*thickness)
    possible=np.flatnonzero((saliency>.054)&(r[ids,0]>.023))
    rng=np.random.default_rng(opt['seed'])
    # Give the strongest measured excess first choice of a physically separated site.
    order=possible[np.argsort(-saliency[possible]+.17*rng.random(len(possible)))]
    saliency=saliency[order]
    ids=ids[order]
    n=normal[order]
    grown=branch(p[ids],n,rng,opt)
    limits=read(ROOT/'configs/anchor.json')
    grown,_=seat(grown,surface,*limits['scalp'],limits['repeat']+6)
    gap=surface.distance(grown)[0]
    ok=(gap[:,0]<-.003)&(gap[:,-1]>.052)&(np.min(gap[:,1:],axis=1)>-.051)
    order=np.flatnonzero(ok)
    order=order[spaced(p[:,0],grown[order,0],opt['root_separation_mm'])]
    if len(order)<opt['minimum']:
        raise Insufficient('Not enough separated growth sites')
    ids,grown=ids[order],grown[order]
    tone=rng.triangular(.01,.046,.185,size=len(ids))
    rank=rng.random(len(ids))
    np.savez(file,ids=ids,points=grown,tone=tone,rank=rank,active=saliency[order])
    details=dict(source=registration(src),initial=len(p),proposed=len(ids),file=file.relative_to(CP).as_posix(),
                 sha=digest(file),contact=stats(gap[order][:,[0,-1]]),settings=opt,scene=digest(src/'matched.png'),
                 caveat='Individual secondary follicles, offset, curvature and pigment inferred. Supported by observed spatial frequency only.')
    write(record,details)
    print('Inferred sibling candidates',details['proposed'],'contacts',details['contact'],flush=True)
    return details


def exposure(src,lab,view,record,modes,seed,samples,cpu=False):
    from .runtime import blender
    from .waterline import border
    from .feedback import load_rgb
    from .optical_series import check
    import os
    ctx=domain(view)
    file=src/'portrait.blend'
    rect=ctx['box']
    size=list(view['rgb'].shape[1::-1])
    plan=dict(model=digest(file),version=src.name,resolution=size,guides=record,trials=modes,
              box=rect,border=border(rect,size),seed=seed,samples=samples)
    path=lab/'plan.json'
    if path.exists() and read(path)!=plan:
        raise ValueError('Changed tuft calibration')
    write(path,plan)
    status=lab/'series.json'
    if not status.exists():
        blender('Scalp structure','probe_tufts','study',lab,file=file,log=lab/'cycles.log')
    log=read(status)
    if not check(lab,log):
        if cpu:
            raise ValueError('Mixed illumination devices')
        prior=os.environ.get('PORTRAIT_DEVICE')
        try:
            os.environ['PORTRAIT_DEVICE']='CPU'
            return exposure(src,lab/'cpu',view,record,modes,seed,samples,True)
        finally:
            if prior is None:
                os.environ.pop('PORTRAIT_DEVICE',None)
            else:
                os.environ['PORTRAIT_DEVICE']=prior
    rows=[]
    for i,row in enumerate(log):
        image=load_rgb(lab/f'{i:03d}.png')[ctx['area']]
        metrics=score(ctx,image)
        print('Tuft',i,[round(x,6) for x in metrics.values()],row['statistics'],flush=True)
        rows.append(dict(metrics,geometry=row['statistics'],entry=lab.relative_to(CP).as_posix()))
    write(lab/'evaluation.json',rows)
    return rows


def study(src,lab,view,opt=OPT):
    previous=WORK/read(WORK/'temple_density.json')['best']
    guide_record=guide(previous,lab,view,opt)
    if registration(src)!=guide_record['source']:
        raise Insufficient('Existing scalp changed after measurement')
    lab=lab/src.name
    rows=exposure(src,lab/'search',view,guide_record,opt['modes'],opt['seed'],opt['samples'])
    picked=min(range(1,len(rows)),key=lambda j:rows[j]['fit'])
    winner=opt['modes'][picked]
    controls=exposure(src,lab/'check',view,guide_record,[None,winner],opt['seed']+550,opt['confirm_samples'])
    qualified=passed(rows[0],rows[picked],opt) and passed(*controls,opt)
    report=dict(version=src.name,rows=rows,selected=picked,tests=controls,qualified=qualified,mode=winner,guide=guide_record)
    write(lab/'choice.json',report)
    return report


def proposal(src,folder,cfg,view):
    """Test finer offset growth on over-resolved hair bundles. Keep source roots fixed. Require a second Cycles exposure and an improvement of the spatial frequency profile on unseen cells."""
    from .lash_fit import revise
    result=study(src,folder/'growth',view)
    if not result['qualified']:
        raise Insufficient('Shorter neighbouring hairs did not improve both independent scalp measurements')
    spec=dict(mode=result['mode'],guide=result['guide'])
    field=cfg['optical_scene']['filament']['scalp']
    def update(key,p,r):
        if key!='scalp':
            return p,r,None
        with np.load(CP/spec['guide']['file']) as data:
            q,t,c,stats=mix(p,r,np.load(CP/field['file']),data,spec['mode'])
        out=folder/'scalp.npy'
        np.save(out,c)
        field.update(file=out.relative_to(CP).as_posix(),sha=digest(out))
        return q,t,stats
    change=revise(src,folder,cfg,update)
    cfg['native']=dict(tufts=spec)
    cfg['quality']=read(src/'params.json')['quality']
    return dict(selection=result,update=change,notes=result['guide']['caveat'])


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .feedback import load_rgb
    from .analyze_photos import selected
    view=selected()[0]
    ctx=domain(view)
    a,b=[score(ctx,load_rgb(loc/'matched.png',view['rgb'].shape[1::-1])[ctx['area']]) for loc in (parent,folder)]
    metrics=consistency(parent,folder,before,after,['hair','forehead','head'])
    g=OPT['guard']
    ok=(passed(a,b) and metrics['dino'][1]<metrics['dino'][0]*g['dino'] and
        metrics['regional'][1,0]<metrics['regional'][0,0]*g['regional'] and
        metrics['aligned'][1]>metrics['aligned'][0]-g['id'] and
        after['regions']['skin']['delta_e76']<before['regions']['skin']['delta_e76']+g['colour'])
    return bool(ok),dict(before=a,after=b,**metrics)


def prepare(src,dst,view):
    """Save the native curve edit before using the common confirmation and evaluation stages."""
    from . import revision
    from .polish import candidate
    from .runtime import blender
    change=dst/'changes.json'
    if not change.exists():
        _,cfg=candidate(src,dst.name)
        if not cfg.get('native'):
            raise Insufficient('No verified optical parent')
        cfg.setdefault('inherited',[]).append(cfg.pop('native'))
        detail=proposal(src,dst,cfg,view)
        write(dst/'params.json',cfg)
        write(change,dict(parent=src.name,previous_loss=read(src/'metrics.json')['loss'],
                          updates=detail,rationale=proposal.__doc__))
    req=revision.request(src,dst)
    if not revision.reusable(dst,req):
        if (dst/'scene.json').exists():
            raise ValueError('Tuft portrait differs from its calibration')
        blender(dst.name+'-prepare','probe_tufts','prepare',dst,file=src/'portrait.blend',log=dst/'prepare.log')
    if not revision.reusable(dst,req) or read(dst/'prepared.json')['operations']!=['tufts']:
        raise ValueError('Unconfirmed native scalp edit')


def main():
    import time
    from .analyze_photos import selected
    from .revision import search
    parent=WORK/read(WORK/'scalp_colour.json')['best']
    dst=WORK/'p177_tufts'
    selector=WORK/'tufts.json'
    if selector.exists() and read(selector)['initial']==parent.name:
        return
    view=selected()[0]
    skip=''
    start=time.monotonic()
    try:
        if 'hairline' not in view['ann'] or 'scalp' not in read(parent/'params.json').get('optical_scene',{}).get('filament',{}):
            raise Insufficient('Missing hair registration')
        prepare(parent,dst,view)
    except Insufficient as e:
        skip=str(e)
        if dst.exists():
            archive=WORK/'rejected'/dst.name
            archive.mkdir(parents=True,exist_ok=True)
            i=0
            while (archive/str(i)).exists():
                i+=1
            dst.rename(archive/str(i))
    search('scalp_colour','tufts',dst.name,proposal,criterion,
           'front face left45 right45 left90 right90 back',reason=skip)
    print('Scalp review elapsed',time.monotonic()-start,flush=True)


if __name__=='__main__':
    main()
