"""Recover spatially varying fractional strand updates from competing Cycles relief tests."""
import cv2 as cv
import numpy as np
from .common import ROOT,CP,read
from .feedback import WORK,load_rgb
from .lash_fit import revise
from .hair_density import geometry
from .coverage import read_hair
from .regions import blur,smooth
from .raster import sample


def strength(a,b,y,sigma):
    """Local bounded secant. Suppress changes which are smaller than the noise floor."""
    change=b-a
    goal=y-a
    light=blur(change,sigma*.63)
    signal=blur(goal,sigma*.63)
    top=blur(light*signal+.21*change*goal,sigma)
    bottom=blur(light**2+.21*change**2,sigma)
    return np.clip(top/(bottom+.00039),0.,1.5)


def combine(p,r,candidate,gauge,s):
    n=len(p)
    if len(candidate)<n or np.max(abs(p[:,0]-candidate[:n,0]))>.00003:
        raise ValueError('A local strand update must preserve follicle correspondence')
    x=np.minimum(s[:n],1.)
    body=p+(candidate[:n]-p)*x[:,None,None]
    size=r+(gauge[:n]-r)*s[:n,None]
    active=np.flatnonzero(s[n:]>.128)+n
    v=np.concatenate([body,candidate[active]])
    radii=np.concatenate([size,gauge[active]*s[active,None]])
    return v,np.clip(radii,.00012,.053)


def proposal(parent,folder,cfg,view):
    """Estimate a separate fractional brow update for each guide. Extend the hairline only where rendered density is still missing."""
    from .temples import candidates,inputs
    from .groom_evidence import ridge
    from .generate_textures import png
    opt=read(ROOT/'configs/guides.json')
    trial=WORK/'p46_arch'
    original=WORK/read(trial/'changes.json')['parent']
    aim=view['rgb'].astype('f')/255.
    def luma(file):
        return cv.cvtColor(load_rgb(file/'matched.png',view['rgb'].shape[1::-1]),cv.COLOR_RGB2GRAY)
    px=view['row']['face_width_px']/710.
    cam,depth,nrm=geometry(parent)
    image=load_rgb(parent/'matched.png',view['rgb'].shape[1::-1])
    y=cv.cvtColor(aim,cv.COLOR_RGB2GRAY)
    a=luma(original)
    weight=strength(a,luma(trial),y,opt['sigma']*px)
    weight=np.clip(weight,.0,opt['max_brow'])
    png(folder/'density_response.png',weight/opt['max_brow'])
    rng=np.random.default_rng(opt['seed'])
    _,dist,_,rendered,error=inputs(view,image)
    def change(key,p,r):
        if key=='brows':
            old,oldr=read_hair(original,key)
            new,rad=read_hair(trial,key)
            xy=cam.project(new)
            take=sample(weight,xy).mean(1)
            p,r=combine(old,oldr,new,rad,take)
            contrast=sample(blur(rendered-y,6.73*px),cam.project(p)).mean(1)
            r*=1.+opt['feedback_gain']*np.tanh(contrast[:,None]/.103)
            return p,r,dict(kept=len(p)-len(old),proposed=len(new)-len(old),adjustment=np.percentile(take,[10,50,90]))
        if key=='lashes':
            q,w=read_hair(trial,key)
            verified=read(trial/'changes.json').get('diagnostic',{}).get('lash_check',False)
            if verified and p.shape==q.shape and np.max(abs(q[:,0]-p[:,0]))<=1.e-4:
                return q,w,dict(from_trial=trial.name,root_change_mm=np.max(abs(q[:,0]-p[:,0])))
        if key=='scalp':
            settings=read(ROOT/'configs/crop.json')
            settings.update(density_per_mm2=opt['front_density'],front_count=opt['new_guides'])
            prob,axis,c=ridge(y,dist>-12.,px)
            # More heterogeneous, fine terminal/downy hair at the observed edge.
            q,w,record=candidates(parent,cam,depth,axis,c,dist+1.32,error,prob,settings,rng)
            if len(q):
                delta=sample(error,cam.project(q)).mean(1)
                keep=delta>.011
                q=q[keep]
                w=w[keep]*opt['temples_extrapolate']
            xy=cam.project(p[:,0])
            sz=sample(dist,xy)
            scale=smooth((98.-sz)/46.)*smooth((p[:,0,2]-12.)/32.)
            scale*=smooth((4.7-abs(cam.depth(p[:,0])-sample(depth,xy)))/4.35)
            delta=sample(error,xy)
            r*=1.+.21*scale[:,None]*np.tanh(delta[:,None]/.096)
            record.update(supplement=len(q))
            return np.concatenate([p,q]),np.concatenate([r,w]),record
        return p,r,None
    result=revise(parent,folder,cfg,change)
    cfg['quality']=opt['samples']
    return dict(**result,settings=opt,basis=[original.name,trial.name])


def criterion(parent,folder,before,after):
    from .hair_density import criterion as bands
    from .temples import criterion as edge
    _,stats=bands(parent,folder,before,after)
    _,line=edge(parent,folder,before,after)
    a,b=stats['previous']['brows']['combined'],stats['measured']['brows']['combined']
    c,d=line['before']['value'],line['after']['value']
    return (b+.72*d<a+.72*c),dict(arch=[a,b],transition=[c,d],all_fibres=stats)
