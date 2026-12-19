"""Reconstruct natural eyelash fans from the fitted attachments and measured eye shape."""
import numpy as np
import cv2 as cv
from .common import CP,CONFIG,ROOT,read
from .regions import smooth,masks,blur,inflate
from .feedback import load_rgb
from .lash_fit import support,check,revise


def shape(p,r,upper,floor,rng,length_factor,width):
    """Compound curves in the gaze frame. The free part follows the sweep of its neighbours."""
    count=len(p)
    s=np.linspace(.0,1.,count)
    root=p[:,0]
    side=1. if root[:,0].mean()>0 else -1.
    t=np.linspace(0.,1.,17)[None]
    band=np.maximum(0.,np.sin(np.pi*s**1.35))**.62
    soft=smooth((s+.009)/.2)*(.26+.74*smooth((1.06-s)/.23))
    # Three-dimensional bend angles vary along the shaft. Shorter hairs separate fans.
    jitter=np.zeros((count,3))
    joint=np.zeros(count)
    start=0
    while start<count:
        end=min(count,start+rng.integers(2,6))
        jitter[start:end]=rng.normal(size=3)
        joint[start:end]=root[start:end,0].mean()-root[start:end,0]
        start=end
    spread,turn,span=jitter.T
    small=rng.uniform(size=count)<(.22 if upper else .31)
    maturity=np.where(small,rng.uniform(.57,.81,count),rng.uniform(.89,1.13,count))
    mean=2.08+4.*band if upper else 1.14+2.62*band
    length=length_factor*mean*maturity*np.clip(1.+.11*span,.79,1.22)
    # Deflection in the anterior / inferior plane, then a finer upward curl near the tip.
    angle=(-.55 if upper else -.427)+turn*.091+rng.normal(0.,.071,count)
    bend=(.88 if upper else -.39)+rng.normal(0.,.123,count)
    yaw=side*((.57 if upper else .71)*s-.12+np.clip(.103*spread,-.24,.24))
    yaw+=rng.normal(.0,.074,count)
    knots=(t[:,1:]+t[:,:-1])/2
    a=angle[:,None]+bend[:,None]*knots**.779
    b=yaw[:,None]+(.126*side*(s-.23)+rng.normal(0.,.069,count))[:,None]*knots
    tangent=np.stack([np.cos(a)*np.sin(b),np.sin(a),np.cos(a)*np.cos(b)],2)
    delta=np.cumsum(tangent*(length/(t.size-1))[:,None,None],axis=1)
    offset=np.pad(delta,((0,0),(1,0),(0,0)))
    offset[:,:,0]+=.64*joint[:,None]*t**1.84
    v=root[:,None]+offset
    # Clear the observed eyelid without stretching the follicle or losing the curl.
    reach=1.-(1.-t)**2
    need=floor(v)-v[:,:,2]+.054+.15*t
    forward=np.maximum(0.,(need[:,1:]/reach[:,1:]).max(axis=1))
    v[:,:,2]+=forward[:,None]*reach
    thickness=(.0185+.0095*band if upper else .0116+.0067*band)
    thickness*=np.where(small,.56,1.)*(.16+.84*soft)*rng.uniform(.76,1.2,count)
    gauge=width*(.39*r[:,0]+.61*thickness)
    profile=(.014+.986*(1.-t**1.26)**1.36)
    return v.astype('f'),np.maximum(.00013,gauge[:,None]*profile).astype('f')


def response(img,band,scale):
    data=img.astype('f')
    high=blur(data,.31*scale)-blur(data,1.46*scale)
    return float(np.sqrt(np.average(high**2,weights=band)))


def bands(view):
    px=view['row']['face_width_px']/710.
    parts=masks(view)
    expanded=inflate(parts['eyes'],8.*px)
    inside=1.-inflate(1.-parts['eyes'],6.*px)
    return (expanded-inside>.26)&(parts['frame']<.21)


def measure(img,view):
    zone=bands(view)
    scale=view['row']['face_width_px']/710.
    return response(cv.cvtColor(img.astype('f'),cv.COLOR_RGB2GRAY),zone,scale)


def proposal(parent,folder,cfg,view):
    """Bend individual eyelashes continuously along their shafts. Match local eye contrast and soften tapered tips while preserving seated roots."""
    opt=read(ROOT/'configs/lid_fan.json')
    rng=np.random.default_rng(opt['seed'])
    floor=support(CP/cfg['material']['bake_dir'],opt['grid_per_mm'])
    def change(key,p,r):
        if key!='lashes':
            return p,r,None
        groups=[]
        stats={}
        start=0
        for side in ('R','L'):
            for row in ('upper','lower'):
                count=CONFIG['groom']['lash_'+row]
                u,w=p[start:start+count],r[start:start+count]
                v,g=shape(u,w,row=='upper',floor,rng,opt[row+'_mm_factor'],opt['width'])
                group=check(v,floor)
                group.update(previous=check(u,floor),max_root_drift_mm=np.max(np.linalg.norm(u[:,0]-v[:,0],axis=1)))
                stats[row+'.'+side]=group
                groups.append((v,g))
                start+=count
        if len(p)!=start:
            raise ValueError('Unexpected eyelash groups')
        return np.concatenate([r[0] for r in groups]),np.concatenate([r[1] for r in groups]),stats
    info=revise(parent,folder,cfg,change)
    cfg['groom']['lashes_brightness']=opt['brightness']
    cfg['groom']['specular']['lashes']=opt['specular']
    cfg.update(quality=opt['samples'])
    return dict(**info,settings=opt)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    stats=read(folder/'changes.json')['updates']
    groups=stats['diagnostics']['lashes']
    response=[measure(z,view) for z in [view['rgb'].astype('f')/255.,load_rgb(parent/'matched.png'),load_rgb(folder/'matched.png')]]
    a,b=before['regions']['eyes'],after['regions']['eyes']
    healthy=all(v['max_root_drift_mm']<.0003 and v['exposed_tips']>.97 for v in groups.values())
    ok=healthy and b['delta_e76']-a['delta_e76']<.6 and abs(response[0]-response[2])<=stats['settings']['error_tolerance']*abs(response[0]-response[1])
    return ok,dict(healthy=healthy,edge_contrast=response,eye_change=b['delta_e76']-a['delta_e76'])
