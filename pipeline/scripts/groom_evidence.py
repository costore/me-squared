"""Trace visible eyebrow and beard axes on the current camera-aligned surface."""
import numpy as np
import cv2 as cv
from .common import CP,ROOT,CONFIG,read,write
from .regions import smooth,blur,inflate,masks
from .raster import sample,rasterize,interpolate
from .groom import unit
from .bake import recompute
from .generate_textures import load_level,png
from .face_model import triangulate
from .reconstruct_face import restore
from .strand_fit import detect_axis


def ridge(image,allowed,px):
    # Double-angle encoding prevents cancellation during interpolation of line fields.
    small=np.maximum(.0,blur(image,1.7*px)-image)
    medium=np.maximum(.0,blur(image,4.1*px)-blur(image,.68*px))
    direction,coherence=detect_axis(blur(image,.39*px),1.86*px)
    x,y=np.moveaxis(direction,-1,0)
    field=np.stack([x*x-y*y,2.*x*y],2)
    probability=allowed*(.74*small+.26*medium)*(.43+.57*coherence)
    return probability,field,coherence


def trace(centers,guidance,length,field,coh,rng,scatter):
    """Integrate unoriented structure-tensor lines from observed hair midpoints."""
    count=len(centers)
    steps=5
    result=np.empty((count,2*steps+1,2),'f')
    result[:,steps]=centers
    cross=np.c_[-guidance[:,1],guidance[:,0]]*np.sign(guidance[:,0:1])
    curvature=np.clip(rng.normal(.247,.166,count),-.23,.57)
    deviation=rng.normal(0.,scatter,count)
    for sign in (-1,1):
        last=centers.copy()
        previous=guidance
        for j in range(1,steps+1):
            xy=sample(field,last)
            angle=.5*np.arctan2(xy[:,1],xy[:,0])
            d=np.c_[np.cos(angle),np.sin(angle)]
            norm=unit(guidance+cross*(deviation+sign*curvature*(j/steps))[:,None])
            d=np.where((d*previous).sum(1,keepdims=True)<0,-d,d)
            alignment=np.maximum(.0,(d*norm).sum(1))
            weight=np.clip(sample(coh,last)*1.12,.0,.94)*smooth((alignment-.28)/.44)
            tangent=unit((1.-weight[:,None])*norm+weight[:,None]*d)
            direction=unit(.49*previous+.51*tangent)
            last=last+direction*length[:,None]*sign/(2.*steps)
            result[:,steps+sign*j]=last
            previous=direction
    return result


def attach(screen,cam,depth,nrm,rng,radius,arch=1.):
    depth_values=sample(depth,screen)
    p=cam.unproject(screen,depth_values)
    n=unit(sample(nrm,screen))
    n_hairs=len(screen)
    t=np.linspace(0.,1.,screen.shape[1])[None,:]
    # The first point is inside the skin for a solid root at any view.
    r=rng.uniform(.71,1.17,n_hairs)[:,None]*radius
    dy=rng.uniform(.13,.78,n_hairs)[:,None]
    lift=arch*(.14*t+dy*np.sin(t*2.68))-.111*(1.-t)**3
    hair=p+lift[:,:,None]*n
    radii=r*(1.-.90*t**1.86)
    return hair.astype('f'),radii.astype('f')


def select_anchors(weight,n,rng):
    prob=np.maximum(weight,0)
    if np.count_nonzero(prob>0)<n:
        raise ValueError('Insufficient unobstructed support')
    valid=np.flatnonzero(prob>0)
    p=prob.ravel()[valid].astype('d')
    indices=rng.choice(valid,n,replace=False,p=p/p.sum())
    rows,cols=np.divmod(indices,weight.shape[1])
    return np.c_[cols,rows]+rng.uniform(-.63,.63,(n,2))


def trim(lines,radii,wanted,limit):
    length=np.linalg.norm(np.diff(lines,axis=1),axis=-1)
    good=(length.max(1)<limit*.29)&(length.sum(1)<limit)&(length.sum(1)>limit*.085)
    valid=np.flatnonzero(good)[:wanted]
    return lines[valid],radii[valid]


def brows(view,cam,depth,nrm,rng,cfg,feedback):
    ms=masks(view)
    image=cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY).astype('f')/255.
    px=view['row']['face_width_px']/710.
    support=blur(inflate(ms['brow'],4.*px),2.4*px)*(1.-ms['frame'])*(depth<5000)
    probability,axis,conf=ridge(image,support,px)
    parts=[]
    mid=view['pts'][168,0]
    y,x=np.ogrid[:len(image),:image.shape[1]]
    more=np.clip(blur(feedback-image,6.45*px)*4.4,-.65,.95)
    # Integrate dark shafts while also allowing the faint, isolated hairs at each tip.
    prob=support*(np.sqrt(.002+probability)*(.83+.58*more))
    for sign in (-1.,1.):
        wt=prob*(sign*(x-mid)>0)
        n=cfg['brow_per_side']
        centers=select_anchors(wt,int(n*1.3),rng)
        u=(abs(centers[:,0]-mid)/px-63.)/222.
        start=1.-smooth(u/.30)
        tail=smooth((u-.56)/.38)
        guidance=unit(np.c_[sign*(1.-.77*start),-.51-1.15*start+1.71*tail])
        length=px*np.clip(rng.lognormal(np.log(26.),.37,len(u)),10.,60.)*(1.-.29*tail)
        hair=trace(centers,guidance,length,axis,conf,rng,.213)
        pos,r=attach(hair,cam,depth,nrm,rng,cfg['brow_radius_mm'])
        parts.append(trim(pos,r,n,11.35))
    return (np.concatenate([d[0] for d in parts]),np.concatenate([d[1] for d in parts])),prob


def steer(v,cam,angle):
    """Rotate around the local ray. Preserve root position and true hair length in mm."""
    root=v[:,:1].astype('d')
    axis=unit(root-cam.origin)
    delta=v-root
    s=np.sin(angle)[:,None,None]
    c=np.cos(angle)[:,None,None]
    result=root+c*delta+s*np.cross(axis,delta)+(1.-c)*axis*np.sum(axis*delta,axis=2,keepdims=True)
    return result.astype(v.dtype)


def crew(pos,view,cam,depth,rng,cfg):
    g=cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY).astype('f')/255.
    px=view['row']['face_width_px']/710.
    _,field,coherence=ridge(g,masks(view)['scalp'],px)
    xy=cam.project(pos[:,0])
    x,y,z=pos[:,0].T
    target=sample(field,xy)
    angle=.5*np.arctan2(target[:,1],target[:,0])
    hair=cam.project(pos[:,-1])-xy
    delta=angle-np.arctan2(hair[:,1],hair[:,0])
    delta=(delta+np.pi/2)%np.pi-np.pi/2
    free=smooth((z-25.)/32.)*smooth((y-86.)/21.)*smooth((4.8-abs(cam.depth(pos[:,0])-sample(depth,xy)))/4.3)
    k=smooth((sample(coherence,xy)-.13)/.43)*free
    turn=np.clip(delta,-.67,.67)*k*cfg['axis_gain']
    # Different strand directions in neighbouring clumps are retained.
    active=np.flatnonzero(k>.001)
    if len(active):
        pos[active]=steer(pos[active],cam,turn[active])
    return pos,dict(steered=int(len(active)),p90_turn_degrees=(np.rad2deg(np.percentile(abs(turn[active]),90))
                                 if len(active) else .0))


def whiskers(view,cam,depth,nrm,rng,opt,feedback):
    px=view['row']['face_width_px']/710.
    m=masks(view)
    image=cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY).astype('f')/255.
    cy=view['pts'][13,1]
    cx=view['pts'][13,0]
    y,x=np.ogrid[:len(image),:image.shape[1]]
    dx=abs(x-cx)/px
    dy=(y-cy)/px
    def area(x0,w,y0,h):
        return np.exp(-((dx-x0)/w)**2-((dy-y0)/h)**2)
    # Use the bounds of the mouth and dark line evidence to separate the moustache,
    # the shorter lower-lip patch and the asymmetrical tuft below the chin.
    coverage=m['skin']*(1.-inflate(m['lip'],3.4*px))**3*(1.-m['nostrils'])*(depth<5000.)
    coverage*=smooth((y-view['pts'][2,1]-px*5)/(px*19.))
    prob,axis,conf=ridge(image,coverage,px)
    prob=(.0027+prob/(.062+image))**1.11*coverage
    # Encourage hair in visibly lighter residuals without raising the density across the whole face.
    deficit=blur(feedback-image,7.4*px)
    prob*=1.+np.clip(deficit*3.37,-.55,.58)
    upper=area(72,56,-88+.0020*dx**2,27)+.94*area(135,46,-38+.52*(dx-134),33)+.29*area(170,24,-4,40)
    soul=area(8,51,77,14)+.095*area(0,21,133,60)
    goatee=area(44,67,219-.00142*dx**2,18)+.23*area(46,59,201-.0017*dx**2,26)
    hair=[]
    for j,zone in enumerate([upper,soul,goatee]):
        n=opt['whiskers'][j]
        weight=prob*np.minimum(1.,zone)**1.6
        weight[weight<.00011]=0.
        if (weight>0).sum()<n*1.6:
            continue
        xy=select_anchors(weight,int(1.39*n),rng)
        u=(xy[:,0]-cx)/px
        v=(xy[:,1]-cy)/px
        if j==0:
            guide=unit(np.c_[np.sign(u)*(.74+.52*smooth((abs(u)-16.)/56.)),.91+.84*smooth((v+60.)/50.)])
        elif j==1:
            guide=unit(np.c_[.025+u*.0062,np.ones_like(v)])
        else:
            guide=unit(np.c_[-.265+.0029*u-.16*smooth((v-200.)/23.),np.ones_like(v)])
        size=opt['length_px'][j]
        length=px*np.clip(rng.lognormal(np.log(size),.39,len(xy)),.47*size,1.84*size)
        line=trace(xy,guide,length,axis,conf,rng,.235)
        pos,r=attach(line,cam,depth,nrm,rng,opt['whisker_radius_mm'],arch=1.15 if j==2 else .89)
        pos,r=trim(pos,r,n,6.4)
        hair.append((pos,r))
    if not hair:
        return None,None
    return (np.concatenate([a[0] for a in hair]),np.concatenate([a[1] for a in hair])),prob*(upper+soul+goatee)


def proposed_groups(parent,folder,cfg,view,opt):
    rng=np.random.default_rng(CONFIG['seed']+162)
    cam=restore(CP/'03_relief')[0].cameras[0]
    v,_,q,_=load_level(0,1)
    v+=np.load(folder/'delta.npy')
    n=recompute(v,q)
    tri=triangulate(q[:11144*4])
    depth,ids,bary=rasterize(cam.project(v),tri,cam.depth(v),cam.w,cam.h,True)
    normals=interpolate(n,tri,ids,bary)
    gray=cv.resize(cv.imread(str(parent/'matched.png'),0),view['rgb'].shape[1::-1],interpolation=cv.INTER_AREA)
    feedback=gray.astype('f')/255.
    old=CP/cfg.get('hair_variant','07_groom')
    bindings=dict(np.load(folder/'bindings.npz'))
    strands=folder/'strands'
    strands.mkdir(exist_ok=True)
    manifest={}
    stats={}
    for group in read(old/'groom.json'):
        with np.load(old/(group+'.npz')) as data:
            pos=data['positions']
            rad=data['radii']
        pos=pos+bindings.get(group,np.zeros_like(pos[:,0]))[:,None]
        if group=='scalp':
            pos,stats['hairline']=crew(pos,view,cam,depth,rng,opt)
        if group=='brows':
            (pos,rad),evidence=brows(view,cam,depth,normals,rng,opt,feedback)
            png(folder/'brow_evidence.png',evidence*2.98)
        if group=='beard':
            new,probability=whiskers(view,cam,depth,normals,rng,opt,feedback)
            if new is not None:
                png(folder/'beard_evidence.png',probability*4.)
                # Retain only short peripheral jaw hairs, distinct from traced central regions.
                take=(abs(pos[:,0,0])>34.)|(pos[:,0,2]<73.)
                ext=pos[take]
                extra=rad[take]
                abscissa=np.linspace(0.,pos.shape[1]-1,new[0].shape[1])
                def resample(field):
                    lo=np.floor(abscissa).astype(int)
                    hi=np.ceil(abscissa).astype(int)
                    t=(abscissa-lo)[None,:,None]
                    return (1.-t)*field[:,lo]+t*field[:,hi]
                pos=np.concatenate([new[0],resample(ext)]).astype('f')
                rad=np.concatenate([new[1],resample(extra[:,:,None])[:,:,0]*.83]).astype('f')
        if len(pos)<10 or not np.isfinite(pos).all() or np.min(rad)<=0.:
            raise ValueError('Invalid groom geometry')
        # The new groups are already on the evaluated pose. No second root offset.
        bindings[group]=np.zeros_like(pos[:,0])
        np.savez(strands/(group+'.npz'),positions=pos.astype('f'),radii=rad.astype('f'))
        manifest[group]=dict(count=len(pos),length_mm=np.linalg.norm(np.diff(pos,axis=1),axis=2).sum(1).mean(),
                             mean_radius_mm=rad[:,0].mean())
    cfg['groom'].update(opt['fibre'])
    cfg['groom']['specular'].update(opt['specular'])
    cfg['hair_variant']=str(strands.relative_to(CP))
    np.savez(folder/'bindings.npz',**bindings)
    write(strands/'groom.json',manifest)
    return dict(settings=opt,stats=stats,groom=manifest)


def proposal(parent,folder,cfg,view):
    """Use image-guided oriented streamlines for brows and beard and turn the front crop with measured shaft directions."""
    opt=read(ROOT/'configs/restoration.json')['guides']
    return proposed_groups(parent,folder,cfg,view,opt)


def criterion(parent,folder,before,after):
    def loss(stats):
        terms=[]
        for key in ('brows','hair','beard'):
            row=stats['regions'].get(key)
            if row:
                terms.append(row['mae_rgb']+.43*abs(row['contrast_render']-row['contrast_photo'])+
                             .60*abs(row['detail_render']-row['detail_photo']))
        return np.mean(terms)
    a,b=loss(before),loss(after)
    return b<a,dict(appearance_error=[a,b])


def trim_fit(parent,folder,cfg,view):
    """Retain recovered fibre flow. Refit density and shaft brightness from local grayscale and texture statistics."""
    from .feedback import WORK
    import copy
    calibrated=read(WORK/'p18_fibres/metrics.json')['regions']
    opt=copy.deepcopy(read(ROOT/'configs/restoration.json')['guides'])
    tuning=read(ROOT/'configs/restoration.json')['trim']
    opt.update(tuning['geometry'])
    opt['fibre'].update(tuning['fibre'])
    opt['specular'].update(tuning['specular'])
    # Account for differences in projected diameter in each group.
    for kind,layer in [('brows','brows'),('beard','beard'),('scalp','hair')]:
        stats=calibrated.get(layer)
        if not stats:
            continue
        gain=(stats['luma_render']+.2)/(stats['luma_photo']+.2)
        opt['fibre'][kind+'_radius']*=np.clip(gain**1.22,.88,1.16)
    return proposed_groups(parent,folder,cfg,view,opt)


def retime(points,radii,count):
    abscissa=np.linspace(0,points.shape[1]-1,count)
    lower=np.floor(abscissa).astype(int)
    upper=np.ceil(abscissa).astype(int)
    t=(abscissa-lower)[None,:]
    pos=points[:,lower]*(1.-t[:,:,None])+points[:,upper]*t[:,:,None]
    r=radii[:,lower]*(1.-t)+radii[:,upper]*t
    return pos.astype('f'),r.astype('f')


def selective(parent,folder,cfg,view):
    """Use per-region sensitivity to retain sparse shafts over measured eyebrow tips and mixed-length chin stubble."""
    from .feedback import WORK
    from .attribution import study
    rng=np.random.default_rng(CONFIG['seed']+791)
    old=CP/cfg.get('hair_variant','07_groom')
    new=WORK/'p19_trim'
    analysis=study(parent,new,view)
    sensitivity=analysis['forward']
    opt=read(ROOT/'configs/restoration.json')['isolation']
    bindings=dict(np.load(parent/'bindings.npz'))
    target=folder/'strands'
    target.mkdir(exist_ok=True)
    result={}
    for name,group in read(old/'groom.json').items():
        original=np.load(old/(name+'.npz'))
        pos,radii=original['positions'],original['radii']
        pos=pos+bindings.get(name,np.zeros_like(pos[:,0]))[:,None]
        if name in ('brows','beard','scalp'):
            traced=np.load(new/'strands'/(name+'.npz'))
            second,r=traced['positions'],traced['radii']
            if name=='scalp':
                pos,radii=second,r
            else:
                pos,radii=retime(pos,radii,second.shape[1])
                if name=='brows':
                    gain=np.clip(.6-abs(min(.0,sensitivity.get('brows',0.)))*13.,.18,.57)
                    def fraction(p):
                        dist=abs(p[:,0,0])
                        return gain*(.37+.94*smooth((dist-14.)/22.))
                    retain=1.-fraction(pos)*.84
                    include=fraction(second)
                else:
                    def fraction(p):
                        return .19+.62*smooth((abs(p[:,0,0])-4.)/23.)*smooth((p[:,0,1]+58.)/17.)
                    retain=1.-fraction(pos)
                    include=fraction(second)
                a=rng.random(len(pos))<retain
                b=rng.random(len(second))<include
                pos=np.concatenate([pos[a],second[b]])
                radii=np.concatenate([radii[a],r[b]])
        np.savez(target/(name+'.npz'),positions=pos.astype('f'),radii=radii.astype('f'))
        bindings[name]=np.zeros_like(pos[:,0])
        result[name]=dict(count=len(pos),mean_radius_mm=radii[:,0].mean(),
                          length_mm=np.linalg.norm(np.diff(pos,axis=1),axis=2).sum(1).mean())
    np.savez(folder/'bindings.npz',**bindings)
    write(target/'groom.json',result)
    cfg.update(hair_variant=str(target.relative_to(CP)))
    cfg['groom'].update(opt['fibre'])
    cfg['groom']['specular'].update(opt['specular'])
    return dict(settings=opt,effects=analysis,groups=result)
