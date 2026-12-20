"""Measure paired bright and dark fibres from a single pose without storing screen textures on hair."""
from functools import partial
import numpy as np
import cv2 as cv
from .common import read,write,digest,CP,ROOT
from .raster import sample
from .regions import blur,smooth
from .strand_fit import detect_axis


def highlights(image,support,px):
    """Both flanks must be darker along a short interval of the unsigned structure tensor."""
    axes,confidence=detect_axis(blur(image,.364*px),1.6*px)
    v,u=np.nonzero(support>.04)
    points=np.c_[u,v].astype('f')
    tangent=axes[v,u]
    normal=np.c_[-tangent[:,1],tangent[:,0]]
    # Distinguish bright compact lines from specular or shadow step edges.
    distances=np.array([-2.56,-1.44,1.44,2.56],'f')*px
    locations=points[:,None,:]+px*tangent[:,None,:]*np.linspace(-2.55,2.55,5,dtype='f')[None,:,None]
    centers=sample(image,locations)
    side=sample(image,locations[:,:,None,:]+normal[:,None,None,:]*distances[None,None,:,None])
    local=np.maximum(.0,centers-np.maximum(.44*side[:,:,0]+.56*side[:,:,1],.44*side[:,:,3]+.56*side[:,:,2]))
    central=local[:,2]
    sustained=.5*local[:,[1,3]].mean(axis=1)+.5*local[:,[0,4]].mean(axis=1)
    response=np.zeros_like(support,dtype='f')
    response[v,u]=support[v,u]*np.sqrt(central*sustained)*(.34+.66*confidence[v,u])
    return response,axes


def maxima(score,direction,count,threshold,px):
    ys,xs=np.where((score>threshold)&(score>=cv.dilate(score,np.ones((3,3),'u1'))))
    order=np.argsort(-score[ys,xs],kind='stable')
    available=np.ones(score.shape,bool)
    selected=[]
    span=int(np.ceil(px*6.7))
    for idx in order:
        if len(selected)>=count:
            break
        x,y=xs[idx],ys[idx]
        if not available[y,x]:
            continue
        selected.append([x,y])
        x0,y0=max(0,x-span),max(0,y-span)
        window=available[y0:y+span+1,x0:x+span+1]
        t,s=np.ogrid[:window.shape[0],:window.shape[1]]
        t=t+(y0-y)
        s=s+(x0-x)
        a,b=direction[y,x]
        window[((s*a+t*b)/6.7)**2+((s*b-t*a)/2.7)**2<px**2]=False
    return np.array(selected,dtype='f').reshape(-1,2)


def thin(visibility,fraction,dark,rng):
    """Stochastic thinning avoids a layer of uniformly thin, overly transparent hairs."""
    keep=np.clip(fraction,0.,1.)
    keep+=np.minimum(keep,1.-keep)*(np.clip(dark,0.,1.)-.5)*1.59
    return rng.random(len(keep))<1.-np.clip(visibility,0.,1.)*(1.-keep)


def compare(target,render,mask,px):
    """Combine low spatial frequency placement, tail contrast and directional coherence."""
    if mask.sum()<32:
        raise ValueError('No visible hairs for a brightness comparison')
    def bands(i):
        mid=i-blur(i,3.4*px)
        fine=i-blur(i,1.2*px)
        d,coh=detect_axis(i,1.7*px)
        # Use locally averaged unoriented directions for a stable regional comparison.
        x,y=np.moveaxis(d,-1,0)
        h=blur((x*x-y*y)*coh,7.4*px)
        v=blur(2.*x*y*coh,7.4*px)
        features=np.r_[fine[mask].std(),-np.percentile(mid[mask],1.),np.percentile(mid[mask],99.),coh[mask].mean()]
        return features,blur(i,4.87*px),np.c_[h[mask],v[mask]]
    a,b,c=bands(target)
    r,s,t=bands(render)
    mismatch=np.abs(np.log((r+.006)/(a+.006)))
    error=abs(target-render)[mask].mean()
    low=abs(b-s)[mask].mean()
    orientation=np.mean(np.linalg.norm(c-t,axis=1))
    return dict(cost=2.*error+2.61*low+.391*orientation+mismatch@[.189,.108,.237,.137],
                observed=a,rendered=r,mae=error,low_band=low,field_error=orientation)


def bundles(key,src,cam,depth,normals,px,p,r,region,view,opt,rng):
    from .hidden_groom import density
    from .groom_evidence import trace,attach
    from .whisker import face_grid
    # In the moustache a sliver of skin is often as bright as a pale fibre.
    # Penalize light standing out only inside the darkest, densest patches.
    cover=density(cam.project(p),r,src.shape,px)
    support=smooth((blur(cover,4.8*px)-.00024)/.021)*region*(depth<680.)
    if key=='beard':
        _,x,y=face_grid(view)
        tips=.47+.53*smooth((209.-y)/21.)
        outside=smooth((abs(x)-72.)/51.)*smooth((26.-y)/37.)
        chin=smooth((y-158.)/32.)*smooth((260.-y)/46.)
        support*=np.clip(.29+.95*outside+.77*chin,0.,1.)*tips
    score,axis=highlights(src,support,px)
    center=maxima(score,axis,opt['count'],opt['min_score'],px)
    guide=sample(axis,center)
    left=center[:,0]<view['pts'][168,0]
    sign=((guide[:,0]<0)!=left) if key=='brows' else guide[:,1]<0
    guide[sign]*=-1
    x,y=np.moveaxis(axis,-1,0)
    field=np.stack([x*x-y*y,2.*x*y],2)
    power=sample(score,center)
    t=smooth((power-.65*opt['min_score'])/(opt['min_score']*1.93))
    distance=px*rng.uniform(*opt['size_px'],len(center))
    screen=trace(center,guide,distance,field,np.minimum(1.,score*15.),rng,.145)
    # Cancel the screen-space shift introduced by growing the hair off the surface.
    pos,width=attach(screen,cam,depth,normals,rng,opt['radius_mm'],arch=opt['arch'])
    depth_mid=cam.depth(pos)
    pos=cam.unproject(screen,depth_mid)
    gauge=width*(.95+.18*t[:,None])*(1.+.272*np.linspace(0.,1.,width.shape[1]))
    lengths=np.linalg.norm(np.diff(pos,axis=1),axis=2)
    cutoff=opt['limit_mm']
    ok=(lengths.max(1)<.279*cutoff)&(lengths.sum(1)<cutoff)&(lengths.sum(1)>cutoff*.158)
    chosen=np.minimum(1.,rng.uniform(.84,1.15,len(t))*(opt['low']+(opt['high']-opt['low'])*t))
    return pos[ok].astype('f'),gauge[ok].astype('f'),chosen[ok],score


def ratio_field(background,before,src,region,px,opt):
    from .hair_density import optical_depth
    initial=optical_depth(background,before,.036)
    goal=optical_depth(background,src,.036)
    keep=np.ones_like(before)
    for weighted,scale in ((.543,4.6),(.457,12.5)):
        actual=blur(initial*region,scale*px)
        wanted=blur(goal*region,scale*px)
        ratio=(wanted+.046)/(actual+.046)
        keep-=weighted*opt['thinning']*smooth((actual-.008)/.119)*np.clip(1.-ratio,0.,1.-opt['coverage_floor'])
    return np.maximum(1.-opt['thin_cap'],keep)


def adjust(key,p,r,visible,site,src,xy,prev,desire,px,opt,rng):
    # Release some clumps, varying the cant of each guide independently. The
    # geometric mean is constrained by the calibrated optical depth field.
    trace=(sample(blur(src,3.58*px)-src,xy)[:,2:-2]).mean(1)
    dark=.5+.5*np.tanh(trace*25.)
    clear=sample(desire,site)
    fraction=clear/(1.+opt['split'])
    keep=thin(visible,fraction,dark,rng)|(prev>.18)
    mult=np.clip(1.+opt['split']+np.minimum(0.,clear-.918)*.55,.9,1.16)
    thickness=np.minimum(.062,r*(1.+(mult-1.)*visible)[:,None])
    displacement=p[:,-1]-p[:,0]
    chord=np.linalg.norm(displacement[:,:2],axis=-1)
    axis=displacement[:,:2]/np.maximum(chord,.001)[:,None]
    tangent=np.c_[-axis[:,1],axis[:,0]]
    span=np.minimum(opt['wander_mm'],chord*opt['slope'])
    move=span*rng.normal(0.,1.,len(span)).clip(-1.97,1.97)*visible*(1.-prev)
    t=np.linspace(0.,1.,p.shape[1],dtype='f')
    changed=p.copy()
    changed[:,:,:2]+=(move[:,None]*t[None]**1.28)[:,:,None]*tangent[:,None]
    return changed[keep],thickness[keep],prev[keep],dict(previous=len(p),removed=int((~keep).sum()),
            width_factor=thickness[keep].sum()/r.sum(),mean_tip_tilt_mm=abs(move[keep]).mean())


def decision_mask(view,key):
    from .hair_density import layers
    from .whisker import face_grid
    m=layers(view)[key]
    if key=='beard':
        _,x,y=face_grid(view)
        m=m*smooth((190.-abs(x))/32.)*smooth((y+103.)/24.)*smooth((262.-y)/26.)
    return m


def recover(parent,folder,cfg,view,key):
    from .whisker import signals,face_grid
    from .anchor import Contact,seat
    from .hair_density import geometry
    from .generate_textures import png
    from .lash_fit import revise
    from .runtime import blender
    cv.setNumThreads(6)
    settings=read(ROOT/'configs/filament.json')
    opt=settings[key]
    bare=folder/'isolated.png'
    if not bare.exists():
        blender(key+' baseline','probe_fibres',bare,key,file=parent/'portrait.blend',log=folder/'isolation.log')
    src,current,skin=signals(view,parent,bare)
    cam,depth,nrm=geometry(parent)
    region=decision_mask(view,key)
    px=face_grid(view)[0]
    rng=np.random.default_rng(settings['seed']+len(key)*81)
    anchors=read(ROOT/'configs/anchor.json')[key]
    scene=cfg['optical_scene']
    ratio=ratio_field(skin,current,src,region,px,opt)
    def change(system,p,r):
        if key!=system:
            return p,r,None
        xy=cam.project(p)
        site=xy.mean(1)
        valid=smooth((1.48-abs(sample(depth,xy[:,0])-cam.depth(p[:,0])))/1.21)
        visible=sample(region,site)*valid
        previous=np.zeros(len(p),'f')
        if key=='beard' and scene.get('shaft'):
            previous=np.load(CP/scene.pop('shaft')['path'])
        extra,width,weight,score=bundles(key,src,cam,depth,nrm,px,p,r,region,view,opt,rng)
        png(folder/'support.png',np.dstack([5.*score,1.-ratio,.3*region]))
        v,g,old,stats=adjust(key,p,r,visible,site,src,xy,previous,ratio,px,opt,rng)
        points=np.vstack([v,extra])
        radii=np.vstack([g,width])
        pigment=np.r_[old,weight].astype('f')
        if len(weight)<1:
            raise ValueError('The photograph cannot resolve individual bright ridges')
        contact=Contact.surface(CP/cfg['material']['bake_dir'])
        revised,info=seat(points,contact,*anchors,5)
        if info['after']['unattached'] or info['after']['submerged_tips']:
            raise ValueError('Fibre contact failure '+str(info))
        path=folder/'pigment.npy'
        np.save(path,pigment)
        scene.setdefault('filament',{})[key]=dict(file=path.relative_to(CP).as_posix(),sha=digest(path),
                 pigment=opt['pigment'],roughness=opt['roughness'],scatter=opt['scatter'])
        stats.update(contact=info,added=len(extra),pigment_quantiles=np.percentile(weight,[5,50,90,98]))
        return revised,radii,stats
    data=revise(parent,folder,cfg,change)
    cfg['groom'][key+'_brightness']=opt['brightness']
    cfg['groom']['specular'][key]=opt['specular']
    cfg['quality']=settings['samples']
    return dict(**data,options=opt,region=key,added_fibres='Positive ridges. Silver pigmentation and reflected light are ambiguous in one image.')


def brows(parent,folder,cfg,view):
    """Separate eyebrow clumps and recover lighter fibres following persistent, edge-rejected highlights."""
    return recover(parent,folder,cfg,view,'brows')


def beard(parent,folder,cfg,view):
    """Recover chin and moustache separation using measured hair-free transport and bright linear responses. Seat against displaced skin."""
    return recover(parent,folder,cfg,view,'beard')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .analyze_photos import selected
    from .whisker import signals,face_grid
    key=read(folder/'changes.json')['updates']['region']
    view=selected()[0]
    px,x,y=face_grid(view)
    area=decision_mask(view,key)>.58
    src,prev,_=signals(view,parent,folder/'isolated.png')
    _,now,_=signals(view,folder,folder/'isolated.png')
    zones={'left':x<0.,'right':x>=0.} if key=='brows' else {
        'moustache':(y<25.)&(abs(x)>64.),'upper':(y<25.)&(abs(x)<=64.),'below':(y>=25.)&(y<118.),'chin':y>=118.}
    result={}
    for name,rect in zones.items():
        active=area&rect
        if active.sum()>=128:
            result[name]=[compare(src,item,active,px) for item in (prev,now)]
    costs=np.mean([[a['cost'] for a in scores] for scores in result.values()],axis=0)
    extra=consistency(parent,folder,before,after,[key])
    score=costs+extra['regional'][:,0]*1.47
    return score[1]<score[0],dict(measured=result,costs=costs,total=score,**extra)
