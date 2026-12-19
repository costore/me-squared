"""Guard the groom at oblique angles where a frontal visibility fit alone is underdetermined."""
import numpy as np
from scipy.spatial import cKDTree
from .regions import smooth
from .common import CP,ROOT,read,write
from .feedback import WORK
from .groom_evidence import retime


def anchored(p,r,observed,gauge,gain,floor):
    """Preserve every root on the scalp. Transfer the proposed tangent in the observed forehead only."""
    distance,idx=cKDTree(observed[:,0]).query(p[:,0])
    seen=distance<.0001
    x,y,z=p[:,0].T
    frontal=smooth((z-30.)/26.)*smooth((y-69.)/23.)*smooth((73.-abs(x))/18.)
    active=seen*frontal*gain
    out=p+(observed[idx]-p)*active[:,None,None]
    out[:,0]=p[:,0]
    rad=r.copy()
    minimum=r*floor
    weight=frontal*gain
    follow=np.maximum(gauge[idx],minimum)
    rad+=(np.where(seen[:,None],follow,minimum)-r)*weight[:,None]
    record=dict(restored=int((~seen).sum()),matched=int(seen.sum()),roots=len(p),
                minimum_relative_radius=(rad/np.maximum(.0001,r)).min())
    return out,rad,record


def read_hair(folder,kind):
    settings=read(folder/'params.json')
    g=settings['groom']
    directory=CP/settings.get('hair_variant','07_groom')
    with np.load(directory/(kind+'.npz')) as strands:
        p,r=strands['positions'],strands['radii']
    with np.load(folder/'bindings.npz') as b:
        p+=b[kind][:,None,:]
    p=p[:,:1]+(p-p[:,:1])*g.get(kind+'_length',1.)
    return p,r*g.get(kind+'_radius',1.)


def balance(parent,folder,cfg,view):
    """Protect all scalp roots and taper the frontal fit by visibility. Reconcile traced facial hair with the original distribution."""
    prev=WORK/read(WORK/'fidelity.json')['best']
    control=WORK/'p29_density'
    data=read(ROOT/'configs/style.json')['coverage']
    out=folder/'strands'
    out.mkdir(exist_ok=True)
    groups=read(CP/read(control/'params.json')['hair_variant']/'groom.json')
    bind=dict(np.load(parent/'bindings.npz'))
    manifest={}
    based={}
    rng=np.random.default_rng(9237)
    for key in groups:
        original,prior_radius=read_hair(prev,key)
        pos,r=read_hair(control,key)
        if key=='scalp':
            pos,r,based=anchored(original,prior_radius,pos,r,data['gain'],data['radius_floor'])
            # Shorter shafts on the fine upper hairline, longer shafts at the temples.
            x,y,z=pos[:,0].T
            factor=1.-.101*smooth((z-44.)/22.)*smooth((y-88.)/18.)*smooth((66.-abs(x))/24.)
            pos=pos[:,:1]+(pos-pos[:,:1])*factor[:,None,None]
        if key in ('beard','brows'):
            original,prior_radius=retime(original,prior_radius,pos.shape[1])
            a,b=cKDTree(pos[:,0]).query(original[:,0])
            shared=a<.0003
            k=data[key+'_mix']
            r[b[shared]]=prior_radius[shared]*k+(1.-k)*r[b[shared]]
            idx=np.flatnonzero((~shared)&(rng.random(len(shared))<data[key+'_missing']))
            pos=np.concatenate((pos,original[idx]))
            r=np.concatenate((r,prior_radius[idx]*.88))
            if key=='beard':
                # Retain the lateral stubble even when its pigment was not directly visible.
                p=pos[:,0]
                side=smooth((abs(p[:,0])-37.)/22.)*smooth((-p[:,1]+6.)/21.)
                pos=pos[:,:1]+(pos-pos[:,:1])*(1.+side*.29)[:,None,None]
        np.savez(out/(key+'.npz'),positions=pos.astype('f'),radii=r.astype('f'))
        bind[key]=np.zeros_like(pos[:,0],dtype='f')
        manifest[key]=dict(count=len(pos),mean_radius_mm=r[:,0].mean(),
                   length_mm=np.mean(np.linalg.norm(np.diff(pos,axis=1),axis=-1).sum(1)))
        cfg['groom'][key+'_radius']=1.
        cfg['groom'][key+'_length']=1.
    np.savez(folder/'bindings.npz',**bind)
    write(out/'groom.json',manifest)
    cfg.update(hair_variant=str(out.relative_to(CP)),quality=data['samples'])
    cfg['groom'].update(data['fibre'])
    cfg['groom']['specular'].update(data['specular'])
    return dict(scalp=based,settings=data,summary=manifest,prior=prev.name,comparison=control.name)


def criterion(parent,folder,before,after):
    change=read(folder/'changes.json')['updates']
    info=change['scalp']
    return (info['restored']>0 and info['minimum_relative_radius']>=change['settings']['radius_floor']-.001),info
