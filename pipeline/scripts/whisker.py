"""Fit sparse, individually placed dark and pale facial fibres using paired Cycles observations."""
import cv2 as cv
import numpy as np
from .common import CP,ROOT,read,digest
from .groom import unit
from .groom_evidence import whiskers,ridge,select_anchors,trace,attach,trim
from .raster import sample
from .hair_density import geometry,layers
from .hair_density import optimize_region,optical_depth
from .feedback import load_rgb
from .runtime import blender
from .regions import smooth,blur,inflate,masks
from .lash_fit import revise
from .generate_textures import png


def offset(template,source,limit):
    """Subpixel lag in the vertical optical density profile with a confidence penalty."""
    x=np.arange(len(template))
    mid=(x>=limit)&(x<len(x)-limit)
    if np.std(template[mid])<1.e-5 or np.std(source)<1.e-5 or mid.sum()<8:
        return 0.,0.
    def center(v):
        d=v-v.mean()
        return d/max(1.e-9,np.linalg.norm(d))
    lags=np.arange(-limit,limit+1)
    a=center(template[mid])
    corr=np.array([center(source[x[mid]+j])@a for j in lags])
    score=corr-.019*(lags/max(1.,limit))**2
    i=score.argmax()
    dx=0.
    if 0<i<len(score)-1:
        prev,at,nxt=score[i-1:i+2]
        dx=.5*(nxt-prev)/max(1.e-8,2.*at-prev-nxt)
    return lags[i]+dx,corr[i]


def retarget(p,screen,weight,cam,depth,nrm):
    """Re-root selected guides at their measured locations. Reject unstable depth folds."""
    n=unit(sample(nrm,screen))
    roots=sample(depth,screen)
    t=np.linspace(0.,1.,screen.shape[1])[None,:]
    limit=np.clip(np.linalg.norm(p[:,-1]-p[:,0],axis=1)*.25,.34,.87)
    lift=limit[:,None]*np.sin(t*2.22)+.125*t-.098*(1.-t)**3
    relocated=cam.unproject(screen,roots)+n*lift[:,:,None]
    length=np.linalg.norm(np.diff(relocated,axis=1),axis=2)
    valid=(length.max(1)<1.42)&(length.sum(1)<6.95)&(roots.max(1)<1000)
    w=np.clip(weight,0.,1.)*valid
    updated=p+w[:,None,None]*(relocated-p)
    return updated.astype(p.dtype),dict(moved=int((w>.5).sum()),excluded=int(((~valid)&(weight>.5)).sum()),
            max_root_mm=np.linalg.norm(updated[:,0]-p[:,0],axis=1).max())


def pale(xy,src,px,trust,threshold):
    """Only persistent positive ridges are evidence of a light hair, and can also be glints."""
    high=blur(src,.39*px)-blur(src,2.78*px)
    evidence=sample(high,xy)[:,1:-1]
    top=np.quantile(evidence,.65,axis=1)
    score=.6*top+.4*evidence.mean(axis=1)
    return trust*smooth((score-threshold*.28)/(threshold*.89))


def signals(view,parent,bare):
    size=view['rgb'].shape[1::-1]
    luminance=lambda rgb:cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    src=luminance(view['rgb'].astype('f')/255.)
    background=luminance(load_rgb(bare,size))
    current=luminance(load_rgb(parent/'matched.png',size))
    return src,current,background


def face_grid(view):
    px=view['row']['face_width_px']/710.
    cx,cy=view['pts'][13,:2]
    y,x=np.ogrid[:view['rgb'].shape[0],:view['rgb'].shape[1]]
    return px,(x-cx)/px,(y-cy)/px


def tracks(view,skin,image):
    px,u,w=face_grid(view)
    values=optical_depth(skin,image,.039)
    shade=blur(values,5.2*px)
    lines=blur(np.maximum(blur(image,2.75*px)-image,0.),3.9*px)
    field=.62*shade+3.37*lines
    rows=np.flatnonzero((w.ravel()>145)&(w.ravel()<280))
    return np.stack([np.mean(field[rows][:,np.flatnonzero(abs(u.ravel()-j)<40)],1)
                     for j in (-73.,0.,73.)])


def alignment(view,skin,src,current,limit):
    px=view['row']['face_width_px']/710.
    pairs=zip(tracks(view,skin,current),tracks(view,skin,src))
    return np.array([offset(a,b,round(px*limit)) for a,b in pairs])


def guide(view,p,cam,depth,nrm,src,lag,opt):
    px,cx,cy=face_grid(view)
    x0,y0=view['pts'][13,:2]
    xy=cam.project(p)
    samples=xy.mean(1)
    u,w=((samples-[x0,y0])/px).T
    sk=abs(sample(depth,xy[:,0])-cam.depth(p[:,0]))
    chin=smooth((w-131.)/47.)*smooth((268.-w)/30.)*smooth((171.-abs(u))/50.)
    visible=smooth((.85-sk)/.71)
    shift=opt['chin_gain']*np.interp(u,[-73.,0.,73.],lag[:,0]*smooth((lag[:,1]-.2)/.47))
    xy[:,:,1]+=(chin*shift)[:,None]
    # Infer unoriented hair directions from the photo, avoiding skin folds and the lip line.
    ms=masks(view)
    box=layers(view)['beard']*(1.-inflate(ms['lip'],5.1*px))
    prob,axis,coh=ridge(src,box,px)
    here=xy.mean(1)
    direction=sample(axis,here)
    midpoint=.5*np.arctan2(direction[:,1],direction[:,0])
    default=xy[:,-1]-xy[:,0]
    deviation=(midpoint-np.arctan2(default[:,1],default[:,0])+np.pi/2.)%np.pi-np.pi/2.
    rotation=opt['direction_gain']*smooth((sample(coh,here)-.118)/.54)*np.clip(deviation,-.72,.72)
    rotation*=sample(box,here)
    centroid=xy-here[:,None,:]
    X,Y=np.moveaxis(centroid,-1,0)
    s,c=np.sin(rotation)[:,None],np.cos(rotation)[:,None]
    xy=here[:,None,:]+np.stack([X*c-Y*s,X*s+Y*c],-1)
    weight=visible*np.maximum(chin,np.minimum(1.,3.6*abs(rotation)))
    adjusted,stats=retarget(p,xy,weight,cam,depth,nrm)
    stats.update(chin_lag=lag,turned=int((abs(rotation)>.22).sum()),mean_abs_turn_deg=np.rad2deg(abs(rotation)).mean())
    return adjusted,stats


def light_fibres(src,valid,view,cam,z,n,rng,opt):
    px,u,w=face_grid(view)
    band=np.exp(-((w-193.)/35.)**2-((u+5.)/104.)**4)
    band+=.93*np.exp(-((w+39.-.48*(abs(u)-124.))/29.)**2-((abs(u)-134.)/36.)**4)
    band+=.44*np.exp(-((w-77.)/16.)**4-(u/74.)**4)
    evidence,axis,coh=ridge(1.-src,valid*band,px)
    score=smooth((evidence-.023)/.093)**1.7
    want=min(189,np.count_nonzero(score)*2//5)
    if want<1:
        return np.empty((0,11,3),'f'),np.empty((0,11),'f')
    xy=select_anchors(score,want,rng)
    cx,cy=view['pts'][13,:2]
    dx=(xy[:,0]-cx)/px
    dy=(xy[:,1]-cy)/px
    guide=unit(np.c_[np.where(dy<0.,np.sign(dx)*.76,-.265+.0018*dx),np.ones_like(dx)])
    size=px*rng.uniform(6.,17.,len(xy))
    line=trace(xy,guide,size,axis,coh,rng,.146)
    pos,width=attach(line,cam,z,n,rng,.041,arch=.89)
    pos,width=trim(pos,width,want,5.8)
    support=pale(cam.project(pos),src,px,np.ones(len(pos)),opt['threshold'])
    ok=support>.21
    return pos[ok],width[ok]


def propose_beard(parent,folder,cfg,view,src,current,skin,opt):
    px,u,w=face_grid(view)
    rng=np.random.default_rng(opt['seed'])
    cam,depth,n=geometry(parent)
    cfg['groom']['beard_brightness']=opt['shaft']['brightness']
    cfg['groom']['specular']['beard']=opt['shaft']['specular']
    cover=optical_depth(skin,current,.039)
    goal=optical_depth(skin,src,.039)
    lag=alignment(view,skin,src,current,opt['chin_lag_px'])
    mask=layers(view)['beard']*(depth<660.)
    # Project only the mid and high bands of density. Preserve a fraction of the broad
    # irradiance gradient for the later photometric solver, especially below the nose.
    broad=blur(goal-cover,26.*px)
    loss=smooth((w-106.)/74.)
    target=np.maximum(.0,goal-(.67-.42*loss)*broad)
    target+=np.maximum(.0,blur(src,2.51*px)-src)*1.35
    png(folder/'before_optical_depth.png',cover/1.48)
    png(folder/'target_optical_depth.png',target/1.48)
    def transform(key,p,r):
        if key!='beard':
            return p,r,None
        fixed,steering=guide(view,p,cam,depth,n,src,lag,opt)
        extra,_=whiskers(view,cam,depth,n,rng,opt['gauge'],current)
        known=len(p)
        if extra is not None:
            fixed=np.concatenate([fixed,extra[0]])
            r=np.concatenate([r,extra[1]])
        fixed,r,data=optimize_region(fixed,r,known,mask,depth,cam,cover,target,opt['gauge'])
        light,width=light_fibres(src,mask,view,cam,depth,n,rng,opt['shaft'])
        fixed=np.concatenate([fixed,light])
        r=np.concatenate([r,width])
        xy=cam.project(fixed)
        trust=sample(mask,xy.mean(1))*smooth((.86-abs(sample(depth,xy[:,0])-cam.depth(fixed[:,0])))/.76)
        weights=pale(xy,src,px,trust,opt['shaft']['threshold'])
        # Vary follicle colours under different lights. No image is used in the hair shader.
        weights*=rng.uniform(.63,1.,len(weights))
        if len(light)>0:
            weights[-len(light):]=rng.uniform(.64,.93,len(light))
        np.save(folder/'shaft.npy',weights.astype('f'))
        data.update(roots=steering,added_pale=len(light),light_pigment_count=int((weights>.27).sum()))
        t=np.linspace(0.,1.,r.shape[1])[None]
        r*=1.+opt['shaft']['taper']*t
        return fixed,r,data
    return revise(parent,folder,cfg,transform)


def proposal(parent,folder,cfg,view):
    """Register the chin tuft to the measured vertical density on three independent strips. Refit whiskers, fine goatee and reflective strands in 3D."""
    cv.setNumThreads(6)
    opt=read(ROOT/'configs/whisker.json')
    bare=folder/'bare_skin.png'
    if not bare.exists():
        blender('beard isolation','probe_fibres',bare,'beard',file=parent/'portrait.blend',log=folder/'isolate.log')
    src,current,skin=signals(view,parent,bare)
    stats=propose_beard(parent,folder,cfg,view,src,current,skin,opt)
    shaft=folder/'shaft.npy'
    cfg['optical_scene']['shaft']=dict(**opt['shaft'],path=shaft.relative_to(CP).as_posix(),sha=digest(shaft))
    cfg['quality']=opt['samples']
    return dict(**stats,options=opt)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    src,prev,skin=signals(view,parent,folder/'bare_skin.png')
    _,current,_=signals(view,folder,folder/'bare_skin.png')
    px,u,w=face_grid(view)
    chin=(abs(u)<126.)&(w>165.)&(w<261.)
    moustache=(abs(u)<176.)&(w<.75)&(w>-106.)&(layers(view)['beard']>.5)
    def quality(img):
        lag=alignment(view,skin,src,img,19.)
        return dict(chin_offset_px=np.mean(abs(lag[:,0])),mean_lag=lag,
              chin_mae=np.mean(abs(src-img)[chin]),upper_mae=np.mean(abs(src-img)[moustache]),
              chin_acuity_ratio=np.std((img-blur(img,2.15*px))[chin])/np.std((src-blur(src,2.15*px))[chin]))
    a,b=map(quality,(prev,current))
    ok=b['chin_mae']<.93*a['chin_mae'] and b['upper_mae']<1.12*a['upper_mae'] and b['chin_offset_px']<a['chin_offset_px']
    return ok,dict(before=a,after=b)
