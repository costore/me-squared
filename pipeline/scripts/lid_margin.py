"""Refit waterline, eyelash-insertion and neighbouring skin on both lids.

Smooth fields follow measured eyelid curves on the displaced mesh. Their
projected basis is sampled at actual lens rays. Exposure and scattering are
correlated in a single photograph so the inverse problem uses anatomical
priors. Follicular and gland detail is procedural at this resolution.
"""
import numpy as np
import cv2 as cv
from scipy.spatial import cKDTree
from scipy.optimize import lsq_linear
from .common import CP,ROOT,read,write,CONFIG
from .feedback import load_rgb
from .regions import smooth,linear,srgb,curve
from .raster import sample
from . import ray_map
from .generate_textures import noise3

OPT=read(ROOT/'configs/lid-margin.json')


def locality(xyz):
    x,y,z=xyz.T
    return smooth((23.-abs(abs(x)-30.))/4.)*smooth((12.6-abs(y-33.))/3.8)*smooth((z-73.)/6.)


def anatomy(sites,ridge,lash):
    """Ciliary orifices in mm and mucocutaneous transition at the lid margin."""
    dense=curve(ridge,980,False)
    distance,index=cKDTree(dense).query(sites)
    # Actual length in millimetres from the lateral canthus.
    length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(dense,axis=0),axis=1))]
    s=length[index]
    taper=smooth((s+.14)/2.8)*smooth((length[-1]-s+.21)/3.16)
    dist=cKDTree(lash).query(sites)[0]
    grain=noise3(sites,.38,OPT['seed'])
    wave=noise3(sites,1.46,OPT['seed']+1)
    d=distance+.042*grain+.068*wave
    # Aperiodic gland openings along the inner line. Never copy a whole strip
    # into a different UV island. Values are calculated at surface positions.
    glands=np.exp(-((d-.18)/.123)**2-((np.sin(3.12*s+.22*wave+1.65*np.sin(.75*s)))/.40)**2)
    wet=np.exp(-(d/.673)**2)*(.94+.03*wave+.043*grain-.16*glands)
    root=np.exp(-((dist+.031*grain)/.48)**2)*(.84+.079*wave)
    outer=smooth((2.91-distance)/1.91)
    weights=np.column_stack([wet,root,.64*outer])*taper[:,None]
    weights[:,1]*=1.-.66*wet
    weights[:,2]*=1.-np.maximum(wet,root)
    return np.clip(weights,0.,1.)


def design(jac,weights):
    return np.einsum('ics,ik->icks',jac,weights).reshape(len(jac)*jac.shape[1],-1)


def solve(A,target,support,prior,ridge,limit):
    m=A.shape[1]
    allow=np.broadcast_to(limit,prior.shape).ravel()
    scales=np.maximum(.4,np.asarray(allow))
    penalty=ridge/(scales**2)
    y=target.ravel().astype('d')
    p=prior.ravel()
    A=A.astype('d')
    x=p.copy()
    for _ in range(OPT['steps']):
        diff=(A@x-y).reshape(-1,3)
        w=support/np.sqrt(1.+np.mean(diff**2,axis=1)/OPT['huber']**2)
        AT=A.T*np.repeat(w,3)
        # Cholesky makes the bounded least-squares dimension independent of
        # the number of measured pixels, while retaining channel coupling.
        root=np.linalg.cholesky(AT@A+np.diag(penalty))
        b=np.linalg.solve(root,AT@y+penalty*p)
        x=lsq_linear(root.T,b,bounds=(-allow,allow),method='bvls',tol=1.e-8).x
    return x.reshape(prior.shape)


def transfer(params,weights,units):
    return 1.+weights@params*units


def masks(parent):
    from .generate_textures import load_level
    from .coverage import read_hair
    v=load_level(0,1)[0]+np.load(parent/'delta.npy')
    lashes=read_hair(parent,'lashes')[0][:,0]
    start=0
    arcs=[]
    for side,base in enumerate([1507,3721]):
        for level,which in enumerate(['upper','lower']):
            count=CONFIG['groom']['lash_'+which]
            ids=np.arange(base+39,base+21,-1) if which=='upper' else np.arange(base,base+21)
            arcs.append((2*side-1,v[ids],lashes[start:start+count]))
            start+=count
    if start!=len(lashes):
        raise ValueError('Unexpected eyelash count')
    def evaluate(sites):
        result=np.zeros((len(sites),len(arcs)*3),'f')
        for i,(side,surface,roots) in enumerate(arcs):
            area=sites[:,0]*side>0.
            result[area,3*i:3*i+3]=anatomy(sites[area],surface,roots)
        result*=locality(sites)[:,None]
        return result/np.maximum(1.,result.sum(1,keepdims=True))
    return evaluate


def screen_masks(v,q,uv,fn,mapper,size):
    from .surface_atlas import chart
    y,x,xyz=chart(v,q,uv,locality(v),size)
    selected=fn(xyz)
    valid=selected.sum(1)>.002
    x,y,selected=x[valid],y[valid],selected[valid]
    projected,visible=ray_map.recover(ray_map.exposure(mapper,'bare'),(size,size))
    # Each ocular UV island is small. Interpolate all the fields in local
    # bounding rectangles to avoid allocating a 4096 x 4096 x 12 tensor.
    active=np.zeros(projected.shape[:2],bool)
    for sl in [slice(0,6),slice(6,12)]:
        present=selected[:,sl].sum(1)>.001
        a,b=x[present],y[present]
        hit=(projected[:,:,0]>=a.min()-1)&(projected[:,:,0]<=a.max()+1)
        hit&=(projected[:,:,1]>=b.min()-1)&(projected[:,:,1]<=b.max()+1)
        active|=hit
    row,col=np.nonzero(active&(visible>.035))
    rays=projected[row,col]
    signals=np.zeros((len(rays),selected.shape[1]),'f')
    buf=np.zeros((size,size),'f')
    for k in range(selected.shape[1]):
        buf[y,x]=selected[:,k]
        signals[:,k]=sample(buf,rays)
    ok=signals.sum(1)>.014
    return row[ok],col[ok],signals[ok],visible[row[ok],col[ok]],projected.shape[:2]


def measure(current,target,w):
    diff=current-target
    luma=diff@np.array([.27,.62,.11])
    chroma=diff-luma[:,None]
    intensity=np.average(abs(luma),weights=w)
    tint=np.average(abs(chroma).mean(1),weights=w)
    return dict(luminance=intensity,chroma=tint,loss=intensity+.66*tint)


class InsufficientData(ValueError):
    pass


def calibrate(parent,folder,view,high,opt=OPT,mapper=ray_map.RESULT,lab=CP/'25_material'):
    from .surface_atlas import process
    from .regions import masks as parts
    from .generate_textures import png
    cv.setNumThreads(4)
    fn=masks(parent)
    with np.load(high/'registered.npz') as f:
        v=np.load(high/'portrait_sculpt.npy')
        y,x,m,w,shape=screen_masks(v,f['q'],f['uv'],fn,mapper,CONFIG['textures']['size'])
    pos=(np.c_[x,y]+.5)*np.array(view['rgb'].shape[1::-1])/np.array(shape[::-1])-.5
    w*=1.-sample(parts(view)['frame'],pos)
    with np.load(mapper/'visibility.npz') as f:
        w*=sample(f['surface'],pos)*(.31+.69*sample(f['fibre'],pos))
    target=sample(view['rgb'].astype('f')/255.,pos)
    current=sample(load_rgb(parent/'matched.png',view['rgb'].shape[1::-1]),pos)
    jac=np.load(lab/'response.npy',mmap_mode='r')
    h,b=jac.shape[:2]
    response=sample(jac.reshape(h,b,-1),(np.c_[x,y]+.5)*[b/shape[1],h/shape[0]]-.5).reshape(-1,3,8)[:,:,:6]
    robust=w*smooth((target.max(1)-.062)/.21)*smooth((.88-current.max(1))/.21)
    scale=view['row']['face_width_px']/710.
    group=np.floor(pos/(opt['block_px']*scale)).astype(int)
    hold=(group[:,0]+2*group[:,1])%5==1
    confidence=robust*(.1+.9*m.sum(1))
    if min(confidence[hold].sum(),confidence[~hold].sum())<38:
        raise InsufficientData('Insufficient eyelid skin visible through the lenses')
    prior=np.tile(np.array(opt['anatomic_prior']),(4,1))
    A=design(response,m)
    coef=solve(A,target-current,confidence*(~hold),prior,opt['ridge'],opt['caps'])
    prediction=(A@coef.ravel()).reshape(-1,3)
    def score(fit):
        return measure(fit,target,confidence*hold)
    original=score(current)
    attempts=[]
    for gain in opt['brackets']:
        attempts.append(dict(gain=gain,**score(current+gain*prediction)))
    best=min(attempts,key=lambda item:item['loss'])
    final=best['gain']*coef
    np.savez(folder/'points.npz',xy=pos,confidence=confidence,test=hold,weights=m,coefficients=final)
    diagnostic=np.zeros((*shape,3),'f')
    diagnostic[y,x]=np.c_[w*hold,w*(~hold),m.sum(1)]
    png(folder/'margin_evidence.png',diagnostic)
    def adjust(sites,base):
        basis=fn(sites)
        factor=transfer(final,basis,opt['units'])
        alb=base['albedo']
        result=dict(albedo=srgb(linear(alb)*factor[:,:3]))
        for i,k in enumerate(['roughness','specular','subsurface']):
            q=base[k]
            result[k]=np.clip(q*factor[:,i+3],np.minimum(.13,q),np.maximum(.84,q))
        return result
    atlas=process(parent,folder,high,locality,adjust)
    return dict(initial=original,options=attempts,selected=best,coefficients=final,atlas=atlas,
          held_effective_pixels=confidence[hold].sum(),support=m.T@confidence)


def proposal(parent,folder,cfg,view):
    """Refine the 3D waterline, follicle colour and specular response with measured Cycles skin derivatives and ray-traced UV footprints. Preserve grey value falloff at the eyelid edge. Gland and capillary detail is inferred."""
    data=calibrate(parent,folder,view,CP/cfg['material']['bake_dir'])
    cfg['quality']=OPT['samples']
    return dict(**data,settings=OPT)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    view=selected()[0]
    with np.load(folder/'points.npz') as f:
        xy,w,held,m=[f[k] for k in ('xy','confidence','test','weights')]
    target=sample(view['rgb'].astype('f')/255.,xy)
    rows=[]
    for path in [parent,folder]:
        data=sample(load_rgb(path/'matched.png',view['rgb'].shape[1::-1]),xy)
        groups=[measure(data,target,w*m[:,i:i+3].sum(1)) for i in range(0,12,3)]
        rows.append(dict(train=measure(data,target,w*~held),test=measure(data,target,w*held),groups=groups))
    match=consistency(parent,folder,before,after,['eyes','periocular'])
    guard=OPT['guard']
    a,b=rows
    ok=(b['test']['loss']<a['test']['loss']*guard['local'] and b['train']['loss']<a['train']['loss']
        and max(item['loss']/prev['loss'] for item,prev in zip(b['groups'],a['groups']))<guard['regional']
        and match['aligned'][1]>match['aligned'][0]-guard['aligned'] and
        match['dino'][1]<match['dino'][0]*guard['dino'])
    return bool(ok),dict(zones_lids=rows,**match)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    search(sys.modules[__name__],'occipital','margin','p112_margins','eye bare_eye face front left45 right45',
           errors=(InsufficientData,))
