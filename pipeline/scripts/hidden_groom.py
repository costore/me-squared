"""Bridge a brow-density discontinuity caused by a pair of glasses in the source image."""
import numpy as np
import cv2 as cv
from .common import ROOT,CP,read
from .hair_density import geometry
from .coverage import read_hair
from .lash_fit import revise
from .regions import smooth,masks,blur,inflate
from .groom_evidence import trace,attach,trim,select_anchors
from .raster import sample
from .groom import unit
from .generate_textures import png
OPT=read(ROOT/'configs/hidden.json')


def deficit(field,support,frame,scale):
    genuine=(1.-frame)*support
    evidence=blur(field*genuine,13.1*scale)/np.maximum(.015,blur(genuine,13.1*scale))
    local=np.clip(evidence,OPT['min_response'],OPT['max_response'])
    target=local*smooth((support-.135)/.685)
    return np.maximum(.0,target-field)*frame


def reliability(support,below,nearby):
    # Only sparse image traces below the frame, very far outside the observed
    # brow arch, are treated as false positives. Keep the isolated upper hairs.
    detached=smooth((.64-support)/.48)*smooth((below-.03)/.31)*nearby
    return np.clip(1.-.91*detached,.09,1.)


def deposits(shape,pixels,weights,sigma):
    field=np.zeros(shape,'f')
    ix,iy=np.rint(pixels).astype(int).T
    ok=(ix>=0)&(iy>=0)&(ix<shape[1])&(iy<shape[0])
    np.add.at(field,(iy[ok],ix[ok]),weights[ok])
    return blur(field,sigma).astype('f')


def density(xy,r,shape,px):
    mid=xy[:,xy.shape[1]//2]
    return deposits(shape,mid,np.clip(r[:,0]/.024,.1,1.54)*px**2,2.85*px)


def guide(xy,r,shape,px):
    d=unit(xy[:,-1]-xy[:,0])
    e=xy[:,xy.shape[1]//2]
    a,b=d.T
    support=np.clip(r[:,0]/.024,.1,1.8)
    h=deposits(shape,e,(a*a-b*b)*support,10.*px)
    v=deposits(shape,e,2.*a*b*support,10.*px)
    amount=deposits(shape,e,support,10.*px)
    c=np.clip(np.hypot(h,v)/np.maximum(.01,amount),.0,1.)
    return np.dstack([h,v]),c


def adjust(p,r,view,cam,depth,nrm,folder):
    from scipy.interpolate import PchipInterpolator
    px=view['row']['face_width_px']/710.
    ms=masks(view)
    support=ms['brow']
    frame=ms['frame']*1.
    xy=cam.project(p)
    mid=xy[:,xy.shape[1]//2]
    active=inflate(frame,15.*px)
    loc=view['ann'].get('brows')
    ratio=np.ones(len(p))
    if loc:
        for arc,hw in zip(loc,view['ann']['brow_widths']):
            u,v=np.array(arc).T
            if np.any(np.diff(u)<=0):
                continue
            s=(mid[:,0]>=u[0]-8*px)&(mid[:,0]<=u[-1]+8*px)
            x=np.clip(mid[:,0],u[0],u[-1])
            center=PchipInterpolator(u,v)(x)
            width=PchipInterpolator(u,hw)(x)
            h=(mid[:,1]-center)/np.maximum(6.*px,width)
            coverage=sample(support,mid)
            proximity=sample(active,mid)
            ratio[s]=reliability(coverage,h,proximity)[s]
    previous=density(xy,r,support.shape,px)
    r=r*ratio[:,None]
    updated=density(xy,r,support.shape,px)
    holes=deficit(updated,support,frame,px)*(depth<5000.)
    field,coherence=guide(xy,r,support.shape,px)
    rng=np.random.default_rng(OPT['seed'])
    count=min(OPT['new_limit'],round(holes.sum()/px**2),np.count_nonzero(holes))
    if count:
        points=select_anchors(holes,count,rng)
        side=np.sign(points[:,0]-view['pts'][168,0])
        u=(abs(points[:,0]-view['pts'][168,0])/px-68.)/212.
        tip=smooth((u-.53)/.45)
        root=1.-smooth(u/.27)
        axis=unit(np.c_[side*(1.-root*.64),-.37+tip*1.50-root*.93])
        length=px*np.clip(rng.lognormal(np.log(23.),.26,len(points)),9.,41.)*(1.-.15*tip)
        line=trace(points,axis,length,field,coherence,rng,.21)
        new,gauge=attach(line,cam,depth,nrm,rng,OPT['gauge_mm'],arch=1.09)
        new,gauge=trim(new,gauge,count,10.481)
        p=np.concatenate([p,new])
        r=np.concatenate([r,gauge])
    current=density(cam.project(p),r,support.shape,px)
    zone=frame*support
    png(folder/'occluded_follicles.png',np.clip(np.dstack([previous*4.,current*4.,zone]),0.,1.))
    measure=lambda v:np.sum(deficit(v,support,frame,px))/px**2
    return p,r,dict(estimated_sites=float(holes.sum()/px**2),inserted=len(p)-len(xy),inferred=True,
          attenuated=int(np.count_nonzero(ratio<.39)),remaining_deficit=[measure(previous),measure(current)])


def proposal(parent,folder,cfg,view):
    """Close the artificial split in the brow beneath the spectacle rim using adjacent 3D guide density and direction. The hidden hairs are inferred."""
    cam,z,nrm=geometry(parent)
    def update(key,p,r):
        if key!='brows':
            return p,r,None
        return adjust(p,r,view,cam,z,nrm,folder)
    data=revise(parent,folder,cfg,update)
    cfg['quality']=OPT['samples']
    return dict(**data,settings=OPT)


def criterion(parent,folder,before,after):
    info=read(folder/'changes.json')['updates']['diagnostics']['brows']
    diff=after['regions']['brows']['delta_e76']-before['regions']['brows']['delta_e76']
    a,b=info['remaining_deficit']
    return b<=a*.75 and diff<.83,dict(missing_density=[a,b],brow_delta_e_change=diff)
