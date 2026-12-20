"""Calibrate individual shaft thickness and the proportion of highlighted fibres."""
import cv2 as cv
import numpy as np
from .common import CP,ROOT,read,digest
from .regions import smooth,blur
from .whisker import signals,face_grid,pale,alignment
from .hair_density import layers,geometry,optical_depth
from .raster import sample
from .lash_fit import revise
from .generate_textures import png


def relative(measured,goal,active,px,minimum,gain):
    coverage=blur(measured*active,5.3*px)
    desired=blur(goal*active,5.3*px)
    # The offset damps the change in the penumbra. Do not thin sparse parts.
    factor=np.clip((desired+.026)/(coverage+.026),minimum,1.)
    return 1.-gain*smooth((coverage-.013)/.127)*(1.-factor)


def redistribute(r,factor,score,silver,rng,boost,rmax):
    """Keep the expected summed width, with fewer and more discernible local hairs."""
    mix=smooth((1.-factor)/.46)
    multiplier=1.+(boost-1.)*mix
    chance=factor/multiplier
    chance+=np.minimum(chance,1.-chance)*mix*(np.clip(score,0.,1.)*2.-1.)*.88
    keep=(rng.random(len(factor))<chance)|(silver>.28)
    revised=r*np.where(silver>.28,1.,multiplier)[:,None]
    return keep,np.minimum(revised,rmax)


def proposal(parent,folder,cfg,view):
    """Recover fine gaps in dense beard regions by fitting the integrated shaft width to a hair-free control. Preserve strand highlights and directions."""
    cv.setNumThreads(6)
    opt=read(ROOT/'configs/gauge.json')
    rng=np.random.default_rng(opt['seed'])
    shaft=cfg['optical_scene']['shaft']
    old=CP/shaft['path']
    pale_prev=np.load(old)
    src,current,skin=signals(view,parent,old.parent/'bare_skin.png')
    px,u,w=face_grid(view)
    cam,depth,normals=geometry(parent)
    mask=layers(view)['beard']
    cover=optical_depth(skin,current,.038)
    want=optical_depth(skin,src,.038)
    ratio=relative(cover,want,mask,px,opt['min_ratio'],opt['gain'])
    png(folder/'target_gauge.png',ratio)
    def adjust(key,p,r):
        if key!='beard':
            return p,r,None
        xy=cam.project(p)
        site=xy.mean(1)
        visible=smooth((1.23-abs(sample(depth,xy[:,0])-cam.depth(p[:,0])))/1.01)
        useful=sample(mask,site)*visible
        # Limit the adjustment to the local lower face. Reprojection can coincide with hidden sideburns.
        confidence=sample(smooth((185-abs(u))/42.)*smooth((w+110.)/19.)*smooth((268.-w)/27.),site)*useful
        factor=1.-(1.-sample(ratio,site))*confidence
        dark=sample(blur(src,2.9*px)-src,xy)[:,1:-1].mean(1)
        score=.5+.5*np.tanh(dark*34.)
        lighter=np.maximum(pale_prev,pale(xy,src,px,useful,.078)*opt['highlight'])
        keep,gauge=redistribute(r,factor,score,lighter,rng,opt['redistribute'],opt['max_radius_mm'])
        gauge*=1.+(lighter*opt['taper_boost'])[:,None]*np.linspace(0.,1.,gauge.shape[1])
        known=confidence>.56
        light=lighter[keep]
        np.save(folder/'shaft.npy',light.astype('f'))
        return p[keep],gauge[keep],dict(visible_adjusted=int(((factor<.9)&known).sum()),
            retained_total=int(keep.sum()),original=len(p),kept_pale=int((light>.24).sum()),
            relative_width=gauge[keep&known].sum()/r[known].sum(),
            mean_radius_um=[1.e3*r[known,0].mean(),1.e3*gauge[keep&known,0].mean()])
    stats=revise(parent,folder,cfg,adjust)
    shaft.update(path=(folder/'shaft.npy').relative_to(CP).as_posix(),sha=digest(folder/'shaft.npy'),
                 control=(old.parent/'bare_skin.png').relative_to(CP).as_posix(),reflectance=opt['reflectance'])
    cfg['groom']['beard_brightness']=opt['brightness']
    cfg['groom']['specular']['beard']=opt['specular']
    cfg['quality']=opt['samples']
    return dict(**stats,options=opt)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    px,u,w=face_grid(view)
    control=CP/read(folder/'params.json')['optical_scene']['shaft']['control']
    src,prev,skin=signals(view,parent,control)
    _,now,_=signals(view,folder,control)
    active=(layers(view)['beard']>.66)
    zones=[(w>164.)&(w<255.)&(abs(u)<139.),active&(w<4.)&(w>-117.)&(abs(u)<181.)]
    def report(img):
        strength=[np.std((img-blur(img,2.1*px))[m])/np.std((src-blur(src,2.1*px))[m]) for m in zones]
        return dict(contrast_ratios=strength,mae=[np.mean(abs(img-src)[m]) for m in zones],
                     bias=[np.mean((img-src)[m]) for m in zones],
                     lag_px=np.mean(abs(alignment(view,skin,src,img,19.)[:,0])))
    prev,now=map(report,[prev,now])
    ok=sum(now['mae'])<sum(prev['mae']) and np.mean(abs(np.array(now['bias'])))<np.mean(abs(np.array(prev['bias'])))
    return ok,dict(prior=prev,new=now)
