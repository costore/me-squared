"""Use narrow-band eyebrow residuals to recover the sparse guard hairs over the arches."""
import numpy as np
import cv2 as cv
from .common import ROOT,CP,CONFIG,read
from .hair_density import geometry
from .regions import blur,smooth,masks,inflate
from .feedback import load_rgb
from .groom_evidence import select_anchors,trace,attach,trim,ridge
from .groom import unit
from .raster import sample
from .lash_fit import support,check,revise


def irregular(pos,radius,upper,depth,rng):
    n=len(pos)
    side=np.sign(np.median(pos[:,0,0]))
    s=np.linspace(.0,1.,n)
    t=np.linspace(0.,1.,pos.shape[1])[None]
    # A thin transition at the tear duct and the outer canthus, with unevenly
    # spaced fans. Each neighbouring group reaches a common tip direction.
    dense=smooth((s-.034)/.22)*(.47+.53*smooth((1.-s)/.13))
    root=pos[:,0].copy()
    clump=np.zeros(n,'f')
    amount=np.ones(n,'f')
    start=0
    while start<n:
        end=min(n,start+int(rng.integers(2,6 if upper else 5)))
        x=root[start:end,0]
        clump[start:end]=(.52 if upper else .39)*(np.mean(x)-x)
        amount[start:end]=rng.uniform(.63,1.14)
        start=end
    occluded=rng.random(n)<(.125 if upper else .28)
    gain=np.clip(rng.normal(1.,.126,n)*amount*(.63+.42*dense),.57,1.27)
    gain[occluded]*=.77
    variation=pos-pos[:,:1]
    motion=variation*gain[:,None,None]
    drift=rng.normal(0.,.24 if upper else .19,n)
    travel=np.where(upper,.14,.24)*s*side
    motion[:,:,0]+=(drift+travel)[:,None]*t+clump[:,None]*t**1.6
    if upper:
        motion[:,:,1]+=-.44*np.sin(np.pi*t*.88)*dense[:,None]
    else:
        motion[:,:,1]+=(.23+rng.normal(0.,.12,n))[:,None]*t**2
    out=motion+root[:,None]
    dist=depth(out)
    bow=1.-(1.-t)**3
    shift=np.maximum(0.,(dist[:,1:]+.06+.06*t[:,1:]-out[:,1:,2])/bow[:,1:])
    out[:,:,2]+=np.max(shift,axis=1,keepdims=True)*bow
    scale=np.where(occluded,.33,.96)*(.185+.815*dense)*rng.uniform(.78,1.11,n)
    if not upper:
        scale*=.86
    gauge=radius[:,:1]*scale[:,None]*(.029+.971*(1.-t**1.68)**1.09)
    return out.astype('f'),np.maximum(gauge,.00012).astype('f')


def balance(points,delta,mask,base,amount):
    q=sample(delta,points)
    active=np.clip(sample(mask,points),0.,1.)
    growth=base+amount*np.tanh(q/.089)
    return 1.+active*(growth-1.)


def measured(view,rendered,cam,depth,nrm,rng,opt):
    ms=masks(view)
    px=view['row']['face_width_px']/710.
    image=cv.cvtColor(view['rgb'].astype('f')/255.,cv.COLOR_RGB2GRAY)
    delta=blur(rendered-image,4.2*px)
    zone=blur(inflate(ms['brow'],7.5*px),2.7*px)*(1.-ms['frame'])*(depth<5000)
    evidence,axis,c=ridge(image,zone,px)
    layers=[]
    x=np.arange(image.shape[1])[None].astype('f')
    center=view['pts'][168,0]
    for side in (-1.,1.):
        weight=(.003+evidence)**.94*zone*(side*(x-center)>0)
        weight*=np.clip(.42+delta*6.7,.017,1.75)
        n=opt['guides_per_side']
        if np.count_nonzero(weight>.00001)<2*n:
            continue
        xy=select_anchors(weight,round(n*1.35),rng)
        u=(abs(xy[:,0]-center)/px-63.)/222.
        start=1.-smooth(u/.3)
        tail=smooth((u-.46)/.44)
        slope=unit(np.c_[side*(1.-.745*start),-.415-1.42*start+1.57*tail])
        length=px*np.clip(rng.lognormal(np.log(24.),.39,len(u)),8.,52.)*(1.-.28*tail)
        curve=trace(xy,slope,length,axis,c,rng,.322)
        pos,r=attach(curve,cam,depth,nrm,rng,opt['gauge_mm'],arch=1.33)
        pos,r=trim(pos,r,n,11.73)
        layers.append((pos,r))
    return layers,delta,zone


def proposal(parent,folder,cfg,view):
    """Add residual-guided arch hairs, correct local brow density and groom individual lash fans near the tear ducts."""
    opt=read(ROOT/'configs/arch.json')
    rng=np.random.default_rng(opt['seed'])
    cam,depth,nrm=geometry(parent)
    rendered=cv.cvtColor(load_rgb(parent/'matched.png',view['rgb'].shape[1::-1]),cv.COLOR_RGB2GRAY)
    extra,delta,zone=measured(view,rendered,cam,depth,nrm,rng,opt)
    def update(key,p,r):
        if key=='brows':
            midpoint=cam.project(p[:,p.shape[1]//2])
            factor=balance(midpoint,delta,zone,opt['growth'],opt['strength'])
            r*=factor[:,None]
            # Preserve photographic streamline directions and all previous roots.
            # A thinner terminal segment avoids a cut, rigid brush appearance.
            t=np.linspace(0.,1.,p.shape[1])[None]
            r*=1.-.52*t**4
            r[:]=np.minimum(r,.049)
            for add,gauge in extra:
                p=np.concatenate([p,add])
                r=np.concatenate([r,gauge])
            return p,r,dict(added=int(len(p)-len(factor)),adjustment=np.percentile(factor,[5,50,95]))
        if key=='lashes' and p.shape[1]==13:
            fetch=support(CP/cfg['material'].get('bake_dir','09_sculpt'),32.)
            offset=0
            stats={}
            for side in ('R','L'):
                for part in ('upper','lower'):
                    n=CONFIG['groom']['lash_'+part]
                    selection=slice(offset,offset+n)
                    q,r0=irregular(p[selection],r[selection],part=='upper',fetch,rng)
                    stats[part+'.'+side]=check(q,fetch)
                    p[selection],r[selection]=q,r0
                    offset+=n
            return p,r,stats
        return p,r,None
    record=revise(parent,folder,cfg,update)
    cfg['groom']['brows_brightness']=opt['brightness']
    cfg['groom']['specular']['brows']=opt['sheen']
    cfg['quality']=opt['samples']
    return dict(**record,settings=opt)


def criterion(parent,folder,before,after):
    from .hair_density import criterion as hair_check
    _,info=hair_check(parent,folder,before,after)
    a,b=[info[key]['brows'] for key in ('previous','measured')]
    changes=read(folder/'changes.json')['updates']['diagnostics']
    rooted=all(r['exposed_midpoint']>.98 and r['buried_roots']>.995 and r['exposed_tips']>.98
               for r in changes.get('lashes',{}).values())
    return rooted and b['combined']<a['combined'],dict(before=a,after=b,lash_check=rooted)
