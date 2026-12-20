"""Fit missing follicles between the nostrils and cupid's bow from measured optical attenuation."""
import numpy as np
import cv2 as cv
from scipy.optimize import minimize
from scipy.interpolate import PchipInterpolator
from .common import CP,ROOT,read,write,digest
from .regions import blur,smooth
from .feedback import load_rgb
from .raster import sample
from .transport import LUMA
from .finesse import GuideFailure

OPT=read(ROOT/'configs/whisker-field.json')


def boundaries(line,x):
    p=np.array(line,float)
    # Only the lower of the two rim intersections bounds the philtrum.
    stop=np.argmin(p[:,0])
    end=np.argmax(p[:,0])
    p=p[min(stop,end):max(stop,end)+1]
    pts=np.unique(p[:,0])
    z=[p[p[:,0]==u,1].max() for u in pts]
    return PchipInterpolator(pts,z)(np.clip(x,*pts[[0,-1]]))


def territories(size,mouth,nose,px):
    y,x=np.ogrid[:size[0],:size[1]]
    lip=boundaries(mouth,x)
    nares=boundaries(nose,x)
    mid=.5*(mouth[0][0]+mouth[-1][0])
    half=.5*(mouth[-1][0]-mouth[0][0])
    u=abs((x-mid)/half)
    # Extend the outer whiskers beyond the commissure.
    lip=lip+px*19.*np.maximum(u-1.,0.)
    alar=(y-nares)/px-63.*np.maximum(u-.61,0.)**1.18
    gap=(lip-y)/px
    entrance=smooth((alar-1.4)/5.2)
    root=entrance*smooth((gap-5.6)/7.3)
    bridge=root*smooth((.82-u)/.218)*smooth((38.-alar)/12.)
    body=root*smooth((1.49-u)/.27)*smooth((gap-4.)/7.)*smooth((99.-gap)/23.)
    bow=entrance*smooth(gap/2.2)*smooth((16.-gap)/7.6)*smooth((1.01-u)/.22)
    return {k:v.astype('f') for k,v in dict(bridge=bridge,body=body,bow=bow).items()}


def target_dose(bare,covered,source,support,px):
    """Desired optical depth relative to bare skin. Broad shadows remain with the lighting solve."""
    weight=support.astype('f')
    diff=np.clip(np.log((covered+.04)/(source+.04)),-.65,.78)*weight
    def normalized(k):
        return blur(diff,k*px)/np.maximum(.006,blur(weight,k*px))
    level=np.maximum(.0,np.log((bare+.04)/(covered+.04)))
    return np.maximum(.0,level+(.96*diff-.31*normalized(4.86)-.46*normalized(18.2))*weight)


def estimate(matrix,prior,limit,observations,weight,sigma,penalty,steps):
    """Bounded nonnegative line integral with a symmetric sensor PSF and robust loss."""
    shape=weight.shape
    valid=np.asarray(weight,'d')
    scale=np.mean(np.asarray(matrix.multiply(matrix).T@valid.ravel()))*penalty
    def filt(im):
        return cv.GaussianBlur(im,(0,0),sigma,borderType=cv.BORDER_CONSTANT)
    def predict(x):
        return filt((matrix@x).reshape(shape))
    def objective(x):
        d=predict(x)-observations
        den=np.hypot(.106,d)
        energy=np.sum(valid*(den-.106))*.106+scale*.5*np.dot(x-prior,x-prior)
        adj=filt(valid*(d/den)*.106).ravel()
        return energy,matrix.T@adj+scale*(x-prior)
    sol=minimize(objective,prior,jac=True,method='L-BFGS-B',bounds=list(zip(np.zeros_like(prior),limit)),
          options=dict(ftol=1.e-12,gtol=1.e-8,maxiter=steps))
    def score(x):
        return np.average(abs(predict(x)-observations),weights=valid)
    return sol.x,dict(initial=score(prior),post=score(sol.x),iterations=sol.nit,reason=sol.message,
                      success=bool(sol.success),reg=scale)


def assemble(p,r,pigment,solution,amount,cut):
    if not len(p)==len(r)==len(solution) or len(pigment)>len(p):
        raise ValueError('Inconsistent hair populations')
    old=len(pigment)
    scale=amount*np.asarray(solution)
    scale[:old]+=1.-amount
    scale[:old]=np.maximum(.204,scale[:old])
    keep=np.r_[np.ones(old,bool),scale[old:]>=cut]
    color=np.pad(pigment,(0,len(p)-old))
    return p[keep],(r*scale[:,None])[keep].astype('f'),color[keep]


def select(rows):
    safe=[r for r in rows[1:] if r['safe']]
    if not safe:
        raise GuideFailure('No anchored moustache proposal')
    return min(safe,key=lambda r:r['train']['loss'])['index']


def region(view):
    ann=view['ann']
    px=view['row']['face_width_px']/710.
    masks=territories(view['rgb'].shape[:2],ann['lip_upper'],ann['alar'],px)
    y,x=np.nonzero(masks['body']+masks['bow']>.003)
    w,h=view['rgb'].shape[1::-1]
    gap=round(20*px)
    a,b=max(0,x.min()-gap),max(0,y.min()-gap)
    c,d=min(w,x.max()+gap),min(h,y.max()+gap)
    box=np.s_[b:d,a:c]
    y,x=np.ogrid[:d-b,:c-a]
    tile=max(5,round(px*6))
    held=(y//tile+3*(x//tile))%7==0
    return [a,b,c,d],box,{k:m[box] for k,m in masks.items()},held,px


def layers(parent,folder,view,opt):
    from .runtime import blender
    area,box,masks,hold,px=region(view)
    data=dict(scene=digest(parent/'portrait.blend'),system='beard',box=area,
              seed=opt['seed'],samples=opt['control_samples'],wh=list(view['rgb'].shape[1::-1]))
    path=folder/'isolation.json'
    if path.is_file() and read(path)!=readable(data):
        raise ValueError('Mismatched source for moustache ablation')
    write(path,data)
    status=folder/'occlusion.json'
    if not status.is_file():
        blender('moustache-occlusion','probe_bare',folder,file=parent/'portrait.blend',log=folder/'occlusion.log')
    resp=read(status)
    if digest(path)!=resp['request'] or any(digest(folder/key)!=sha for key,sha in resp['files'].items()):
        raise ValueError('Control layer altered')
    source=view['rgb'][box].astype('f')@LUMA/255.
    return (source,*[load_rgb(folder/name)[box]@LUMA for name in ['isolated_beard.png','trace.png']])


def readable(data):
    return {**data,'box':list(map(int,data['box']))}


def propose_sites(source,covered,bare,mask,held,offset,camera,depth,normals,width,mid,opt,px,contact):
    from .groom_evidence import ridge,trace,attach,select_anchors,trim
    from .groom import unit
    from .anchor import seat
    rng=np.random.default_rng(opt['seed'])
    # Fill the withheld tiles only from their exterior for the orientation prior.
    available=(~held).astype('f')
    filtered=np.where(held,blur(source*available,3.*px)/np.maximum(.002,blur(available,3.*px)),source)
    strength,axis,coherence=ridge(filtered,mask['body']*available,px)
    need=target_dose(bare,covered,filtered,mask['body']*available,px)
    shortage=np.maximum(.0,need-np.maximum(.0,np.log((bare+.04)/(covered+.04))))
    profile=[mask['bridge']*available*(.01+strength+shortage),
             mask['body']*available*(.05+coherence)*(.0019+strength)**1.39,
             mask['body']*available*(.002+shortage)**1.56]
    points=[]
    for weights,count in zip(profile,opt['density'],strict=True):
        if (weights>.0).sum()<57:
            continue
        points.append(select_anchors(weights,min(int((weights>.0).sum()*.68),count),rng))
    if not points:
        raise GuideFailure('No unobstructed facial hair receptors')
    xy=np.vstack(points)
    rel=(xy[:,0]+offset[0]-mid)/width
    guidance=unit(np.c_[1.03*np.tanh(3.01*rel),np.ones(len(rel))])
    length=px*rng.uniform(5.8,17.8,len(rel))*(.832+.168*np.minimum(1.,abs(rel)))
    line=trace(xy,guidance,length,axis,coherence,rng,.171)
    use=(sample(mask['body'],line).mean(1)>.53)&(sample(mask['body'],line).min(1)>.05)
    p,r=attach(line[use]+offset,camera,depth,normals,rng,opt['radius_mm'],arch=.735)
    p,r=trim(p,r,len(p),4.8)
    p,review=seat(p,contact,*read(ROOT/'configs/anchor.json')['beard'],5)
    distance=contact.distance(p[:,[0,-1]])[0]
    lengths=np.linalg.norm(np.diff(p,axis=1),axis=2)
    stable=(distance[:,0]<0.)&(distance[:,1]>0.)&(lengths.sum(1)<5.24)&(lengths.max(1)<.91)
    # Keep distinct follicle openings, permitting the tips to meet.
    from scipy.spatial import cKDTree
    pairs=cKDTree(p[:,0]).query_pairs(.142)
    if pairs:
        stable[np.array(list(pairs))[:,1]]=False
    return p[stable],r[stable],dict(initial=len(p),screened=int(stable.sum()),anchoring=review)


def fit_lines(parent,folder,cfg,view,opt):
    from scipy.spatial import cKDTree
    from .anchor import Contact
    from .centered_guides import align
    from .coverage import read_hair
    from .hair_density import footprint
    from .generate_textures import png
    cv.setNumThreads(6)
    box,_,masks,hold,px=region(view)
    x,y,c,d=box
    offset=np.array([x,y])
    src,bare,already=layers(parent,folder,view,opt)
    projector,depth,normals=align(parent,[-.5,-.5])
    contact=Contact.surface(CP/cfg['material']['bake_dir'])
    p,r=read_hair(parent,'beard')
    last=len(p)
    g=cfg['groom']
    spec=cfg['optical_scene'].get('filament',{}).get('beard')
    pigment=np.load(CP/spec['file']) if spec else np.zeros(last,'f')
    if len(pigment)!=last:
        raise ValueError('Unequal follicle and colour domain')
    style=dict(model=g['model'],brightness=g['beard_brightness'],specular=g['specular']['beard'],
                roughness=spec['roughness'] if spec else .41,scatter=spec['scatter'] if spec else .63,
                pigment=spec['pigment'] if spec else [.87,.782,.649])
    mouth=view['ann']['lip_upper']
    mid=.5*(mouth[0][0]+mouth[-1][0])
    half=.5*(mouth[-1][0]-mouth[0][0])
    q,t,hypothesis=propose_sites(src,already,bare,masks,hold,offset,projector,depth,normals,
                                    half,mid,opt,px,contact)
    free=cKDTree(p[:,0]).query(q[:,0],workers=5)[0]>.118
    p=np.vstack((p,q[free]))
    r=np.vstack((r,t[free]))
    xy=projector.project(p)
    z=projector.depth(p)
    incident=smooth((sample(depth,xy)-z+.164)/.278)
    alpha=sample(masks['body'],xy-offset).max(1)
    dark=1.-.975*np.pad(pigment,(0,len(q[free])))
    active=np.flatnonzero(alpha>.034)
    old=active<last
    prior=old.astype(float)
    shape=hold.shape
    D=2.*r*projector.f/z
    matrix=footprint(xy[active]-offset,D[active],(incident*dark[:,None])[active],shape,1.)
    observed=np.log((bare+.04)/(already+.04))
    body=masks['body']
    weights=(.45*body+1.36*masks['bridge']+.47*body*smooth((bare-.31)/.163))*(~hold)
    training=body*(~hold)
    observed_model=(matrix@prior).reshape(shape)
    trials=[]
    for radius in [.37,.51,.66,.87,1.13]:
        model=blur(observed_model,radius*px)
        gain=np.sum(model*weights*observed)/max(.0001,np.sum(model*model*weights))
        err=np.average(np.abs(observed-model*gain),weights=weights)
        trials.append(dict(radius=radius*px,gain=gain,loss=err))
    fit=min(trials,key=lambda d:d['loss'])
    if fit['gain']<=.02:
        raise GuideFailure('Observed shafts are not dark')
    # Only solve a differential. Preserve any mismatch between the sensor
    # approximation and the actual ablation in the starting exposure.
    model=blur(observed_model,fit['radius'])*fit['gain']
    goal=target_dose(bare,already,src,training,px)
    correction=goal-np.maximum(0.,observed)
    correction+=.28*smooth((goal-.028)/.071)*masks['bridge']*np.maximum(.0,np.log((already+.04)/(src+.04)))
    target=np.maximum(.0,model+correction)
    limit=np.minimum(opt['gain_limit'],.054/np.maximum(.000001,r[active].max(1)))
    limit=np.maximum(prior,limit)
    solution,rec=estimate(matrix*fit['gain'],prior,limit,target,weights,fit['radius'],opt['cost'][1],opt['steps'])
    coeff=np.r_[np.ones(last),np.zeros(len(p)-last)]
    coeff[active]=solution
    coeff[:last]+=(1.-coeff[:last])*(1.-alpha[:last]*dark[:last])
    png(folder/'optical_depth.png',np.dstack([np.maximum(observed,0.),goal,masks['bridge']]))
    bracket=folder/'bracket'
    bracket.mkdir(exist_ok=True)
    table=[dict(index=0,safe=True,total=last)]
    for i,(amount,cut) in enumerate(opt['candidates'],1):
        a,b,f=assemble(p,r,pigment,coeff,amount,cut)
        if len(a)<last or np.any(b<=0.) or not np.all(np.isfinite(a)):
            raise ValueError('Invalid line geometry')
        dist=contact.distance(a[:,[0,-1]])[0]
        root=float(dist[:,0].max())
        tip=float(dist[:,1].min())
        path=bracket/('%02d.npz'%i)
        np.savez(path,p=a,r=b,pigment=f)
        table.append(dict(index=i,total=len(a),added=len(a)-last,safe=root<=0. and tip>=0.,
                 max_root_mm=root,min_tip_mm=tip,radii_um=np.percentile(b[:,0],[5,50,95])*1.e3,
                 amount=amount,cut=cut,style=style,sha=digest(path)))
    report=dict(steps=table,box=box,wh=view['rgb'].shape[1::-1],scene=digest(parent/'portrait.blend'),
          region='beard',samples=opt['probe_samples'],seed=opt['seed'],calibration=trials,transfer=fit,
          options=opt,hypotheses=hypothesis,analysis=rec,fitted=int(len(active)),added_options=int((~old).sum()))
    write(bracket/'schedule.json',report)
    return report


def inspection(view):
    from .groom_fit import descriptor
    bounds,box,masks,hold,px=region(view)
    src=view['rgb'][box].astype('f')/255.
    def compare(path):
        img=load_rgb(path,view['rgb'].shape[1::-1])[box]
        def scores(valid):
            a,b,c=[descriptor(src,img,masks[k]*valid,px) for k in ['bridge','body','bow']]
            return dict(loss=.47*a['loss']+.476*b['loss']+.054*c['loss'],bridge=a,body=b,bow=c)
        return dict(train=scores(~hold),held=scores(hold),all=scores(1.))
    return compare


def bracket(parent,folder,cfg,view,opt=OPT):
    from .runtime import blender
    dest=folder/'bracket'
    request=dest/'schedule.json'
    if not request.is_file():
        fit_lines(parent,folder,cfg,view,opt)
    info=read(request)
    if info['scene']!=digest(parent/'portrait.blend') or info['options']!=opt:
        raise ValueError('Previous moustache data differ')
    status=dest/'complete.json'
    if not status.is_file():
        blender('variable-follicles','probe_population',dest,file=parent/'portrait.blend',log=folder/'bracket.log')
    check=read(status)
    if check['hash']!=digest(request):
        raise ValueError('Changed geometry trial')
    measure=inspection(view)
    rows=[]
    for spec,sha in zip(info['steps'],check['hashes'],strict=True):
        i=spec['index']
        picture=dest/('%02d.png'%i)
        if digest(picture)!=sha:
            raise ValueError('Invalid moustache trial')
        rows.append(dict(index=i,safe=spec['safe'],**measure(picture)))
    i=select(rows)
    selected=dict(rows=rows,selected=i,chosen=info['steps'][i])
    write(folder/'fit_field.json',selected)
    return selected


def pad_legacy(pale,n):
    if n<len(pale):
        raise ValueError('Old pale shaft data includes removed follicles')
    return np.pad(pale,(0,n-len(pale)))


def proposal(parent,folder,cfg,view):
    """Find missing follicles with oriented dark ridges and a measured bare-skin exposure. Calibrate line transmission and spread with Cycles, then fit a sparse population at the displaced surface. Keep pale shafts and measure the upper lip separately."""
    from .lash_fit import revise
    selected=bracket(parent,folder,cfg,view)
    match=selected['chosen']
    archive=folder/'bracket'/('%02d.npz'%selected['selected'])
    if digest(archive)!=match['sha']:
        raise ValueError('Mismatch of measured fibre count')
    with np.load(archive) as f:
        pos,radius,pigment=f['p'],f['r'],f['pigment']
    def change(key,p,r):
        return (pos,radius,match) if key=='beard' else (p,r,None)
    record=revise(parent,folder,cfg,change)
    path=folder/'pigment.npy'
    np.save(path,pigment)
    style=match['style']
    if 'shaft' in cfg['optical_scene']:
        # A run in which the first filament trial was rejected can retain
        # the older pale-shaft layer as well as the new colour ramp.
        legacy=cfg['optical_scene']['shaft']
        previous=CP/legacy['path']
        if digest(previous)!=legacy['sha']:
            raise ValueError('Unmatched original silver whiskers')
        destination=folder/'original_pale.npy'
        np.save(destination,pad_legacy(np.load(previous),len(pos)))
        legacy.update(path=destination.relative_to(CP).as_posix(),sha=digest(destination))
    cfg['optical_scene'].setdefault('filament',{})['beard']=dict(
          file=path.relative_to(CP).as_posix(),sha=digest(path),scatter=style['scatter'],
          pigment=style['pigment'],roughness=style['roughness'])
    cfg['quality']=OPT['samples']
    return dict(measurement=match,contacts=record,options=OPT)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    view=selected()[0]
    measure=inspection(view)
    screen=read(folder/'fit_field.json')
    a,b=[measure(p/'matched.png') for p in [parent,folder]]
    base,alternative=[screen['rows'][i] for i in [0,screen['selected']]]
    local=(alternative['train']['loss']<base['train']['loss'] and
             b['all']['loss']<a['all']['loss'] and b['held']['loss']<a['held']['loss'] and
             b['held']['bridge']['luma_mae']<a['held']['bridge']['luma_mae']*1.017 and
             b['all']['body']['low']<a['all']['body']['low']*1.025)
    match=consistency(parent,folder,before,after,['beard','lips'])
    ok=(local and match['aligned'][1]>=match['aligned'][0]-.023 and
              match['dino'][1]<match['dino'][0]*1.043)
    return bool(ok),dict(local=local,previous=a,final=b,**match)


if __name__=='__main__':
    from .surface_pass import search
    from .analyze_photos import selected
    import sys
    ann=selected()[0]['ann']
    reason='' if 'lip_upper' in ann and 'alar' in ann else 'No supported follicle boundaries'
    search(sys.modules[__name__],'registered','whiskers','p99_follicles','front face bare_face left45',reason,
            errors=(GuideFailure,))
