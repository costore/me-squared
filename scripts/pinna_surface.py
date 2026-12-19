"""Register oblique cartilage charts to *inferred* regions of the existing ears.

Retain asymmetry, camera-facing surface, hair, frames and each ear's attachment.
The held-out targets are two more views of the same generic scan. They measure
consistency with the prior only, never the subject's identity from a new view.
"""
import cv2 as cv
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import cartilage
from .common import CP,ROOT,read
from .face_model import triangulate
from .raster import sample,rasterize
from .bake import recompute,check_normals
from .regions import smooth
from .reconstruct_face import restore

OPT=read(ROOT/'configs/pinna-surface.json')


def support(x,y):
    x=x-.226*(y-12.)
    # Interior, with a roll-off at the outer rim, lobule and anterior root.
    shape=np.hypot(x/16.8,(y-11.6)/27.1)
    return (smooth((1.03-shape)/.21)*smooth((y+14.5)/7.3)*smooth((37.2-y)/6.2)*
            smooth((x+16.9)/6.2)*smooth((15.2-x)/5.4))


def preserve(seen,distance):
    return smooth((.94-seen)/.91)*smooth((distance-2.85)/3.2)


def robust_combine(shifts,weights,tolerance):
    """Cauchy consensus initialized at the weighted median, zero off support."""
    order=np.argsort(shifts,axis=0)
    w=np.take_along_axis(weights,order,axis=0)
    total=w.sum(0)
    index=(w.cumsum(0)>=total*.5).argmax(axis=0)
    center=np.take_along_axis(np.take_along_axis(shifts,order,axis=0),index[None],0)[0]
    for _ in range(3):
        robust=weights/(1.+((shifts-center)/tolerance)**2)
        conf=robust.sum(0)
        center=(shifts*robust).sum(0)/np.maximum(1.e-12,conf)
    return center,np.clip(conf/(.71*len(shifts)),0.,1.)


def blur(field,radius):
    return cv.GaussianBlur(field.astype('f'),(0,0),radius)


def residual(old,target,valid,sigma,cap):
    return np.clip(cartilage.detail(old,target,valid,sigma*1.21),-cap,cap)


def correspondence(current,desired,valid,rate):
    """Align concha, intertragic notch and helix at a scale above scan noise."""
    def derivatives(field):
        dy,dx=np.gradient(blur(field,rate*.83))
        norm=np.sqrt(rate**-2.+dx*dx+dy*dy)
        return np.dstack([dx/norm,dy/norm])
    a=derivatives(current)
    b=derivatives(desired)
    y,x=np.nonzero(valid>.5)
    stride=max(1,len(x)//16500)
    xy=np.c_[x[::stride],y[::stride]].astype('f')
    pts=np.s_[y[::stride],x[::stride]]
    weight=valid[pts]
    if weight.size<24:
        raise ValueError('Not enough facing cartilage in the lateral chart')
    def score(delta):
        error=a[pts]-sample(b,xy+np.asarray(delta)*rate)
        return float(np.average(np.sqrt(.034+np.sum(error**2,axis=1)),weights=weight)
                     +.021*np.square(delta).sum())
    zero=np.zeros(2)
    fit=minimize(score,zero,method='Powell',bounds=[(-1.43,1.43)]*2,
                 options=dict(xtol=.0014,ftol=.00008,maxiter=12))
    shift=fit.x if fit.fun<score(zero)-.000013 else zero
    H,W=current.shape
    uv=np.stack(np.mgrid[:W,:H],axis=-1).transpose(1,0,2).astype('f')
    return sample(desired,uv+shift*rate),dict(offset_mm=shift,before=score(zero),after=score(shift))


def prepare(vertices,q,side,degree,scan,opt):
    rate=opt['grid_per_mm']
    rot=Rotation.from_euler('y',degree,degrees=True).as_matrix().T
    basis=np.array([[0.,0.,side],[0.,1.,0.],[-1.,0.,0.]])@rot
    center=np.array([side*71.,0.,0.])
    local=(vertices-center)@basis
    target,_=cartilage.chart(scan[0]@rot,scan[1],rate)
    desired=cartilage.map_scan(target,rate,read(ROOT/'configs/cartilage.json'))
    tri=triangulate(q)
    depth,xy=cartilage.chart(local,tri,rate)
    y,x=np.mgrid[:len(depth),:depth.shape[1]].astype('f')
    gate=support(x/rate-34.,44.-y/rate)
    def mask(wanted):
        common=(np.minimum(depth,wanted)>-11.3)&(np.abs(depth-wanted)<8.6)
        return gate*smooth((cv.distanceTransform(common.astype('uint8'),cv.DIST_L2,5)/rate-.40)/1.37)
    aligned,stats=correspondence(depth,desired,mask(desired),rate)
    weight=mask(aligned)
    field=residual(depth,aligned,weight,opt['feature_mm']*rate,2.65*opt['cap_mm'])
    stats.update(angle_deg=degree,initial=cartilage.objective(depth,aligned,weight,rate))
    def check(new):
        adjusted,_=cartilage.chart((new-center)@basis,tri,rate)
        return cartilage.objective(adjusted,aligned,weight,rate)
    def evaluate(positions,normals,fine=False):
        positions=(positions-center)@basis
        uv=((positions[:,:2]*[1.,-1.])+[34.,44.])*rate
        cosine=normals@basis[:,2]
        trust=sample(weight,uv)*smooth((cosine-.07)/.54)
        trust*=smooth((1.09-abs(sample(depth,uv)-positions[:,2]))/.83)
        if fine:
            def average(width):
                w=blur(weight,width*rate)
                return blur(field*weight,width*rate)/np.maximum(.048,w)
            a,b=opt['fine_mm']
            signal=(average(a)-average(b))*smooth((weight-.1)/.6)
        else:
            signal=field
        # Chart depth residual at constant lateral position, converted to
        # a normal offset via the directional derivative of signed distance.
        return cosine*sample(signal,uv),trust
    return stats,evaluate,check


def remap(v,q,side):
    patch=(abs(v-[side*71.,8.,2.])<[36.,61.,51.]).all(axis=1)
    vertices=np.flatnonzero(patch)
    local=np.full(len(v),-1,np.int32)
    local[vertices]=np.arange(len(vertices))
    return vertices,local[q[patch[q].all(1)]]


def safety(cam,photo,temple,v,side):
    seen=smooth((1.71-abs(sample(photo,cam.project(v))-cam.depth(v)))/1.29)
    distance=temple.query(v)[0] if temple is not None else np.full(len(v),30.)
    # The tragus sits anterior to the canal. Restrict transfer to the
    # projecting ear and keep the temporal skin and skull position.
    weight=preserve(seen,distance)*smooth((side*v[:,0]-59.25)/7.3)
    return weight,(seen>.94)|(distance<2.85)




def limit_step(rest,v,q,motion):
    """Restrict area compression at folds and smoothly attenuate adjoining vertices.

    Only use convex combinations of the measured normal step and zero. Vertices
    with no observation (and all camera-locked vertices) stay bitwise fixed.
    """
    from scipy.sparse import coo_matrix
    active=np.linalg.norm(motion,axis=1)>.0000001
    tri=triangulate(q)
    tri=tri[active[tri].any(1)]
    def areas(vertices):
        a,b,c=vertices[tri].transpose(1,0,2)
        return np.cross(b-a,c-a).astype(float)
    def dot(a,b):
        return np.einsum('ij,ij->i',a,b)
    a0,old=areas(rest),areas(v)
    ref=dot(a0,old)
    prev=dot(old,old)
    if np.any(ref<=0.) or np.any(prev<=0.):
        raise ValueError('Invalid initial ear orientation')
    # Diffuse a conservative local upper bound through the 1-ring. Use
    # geodesic adjacency to keep restrictions off the opposing, nearby sheet.
    i,j=tri[:,[0,1,2]].ravel(),tri[:,[1,2,0]].ravel()
    g=coo_matrix((np.ones(len(i)),(i,j)),shape=(len(v),len(v))).tocsr()
    g=g+g.T
    degree=np.maximum(g.sum(1).A1,1.)
    step=np.ones(len(v))
    for it in range(36):
        trial=(v+step[:,None]*motion).astype(v.dtype)
        area=areas(trial)
        x=dot(area,a0)/ref
        y=dot(area,old)/prev
        bad=(x<.22)|(y<.49)|(y>2.35)|(dot(area,area)>5.48*prev)
        if not it:
            folds=np.sum((x<0.)|(y<0.))
        if not np.any(bad):
            if check_normals(rest,trial,q) or check_normals(v,trial,q):
                raise ValueError('Incorrect ear orientation after local step')
            return trial,dict(rounds=it,initial_folds=folds,limited_vertices=np.sum(active&(step<.999)),
                      min_step=step.min(),min_retained_area=y.min(initial=1.))
        offenders=np.unique(tri[bad])
        step[offenders]*=.695
        # Three Jacobi sweeps transfer the bound without increasing it.
        for _ in range(3):
            step=np.minimum(step,1.-.80*(g@(1.-step)/degree))
    raise ValueError('No topology-safe concha update')


def solve(parent,rest,q,cam,opt=OPT):
    cv.setNumThreads(4)
    prior=cartilage.source(read(ROOT/'configs/cartilage.json')['scan'])
    temple=None
    if (parent/'optics.npz').exists():
        with np.load(parent/'optics.npz') as file:
            if 'temples' in file:
                temple=cKDTree(file['temples'].reshape(-1,3))
    v=rest+np.load(parent/'delta.npy')
    normals=recompute(v,q)
    photo=rasterize(cam.project(v),triangulate(q),cam.depth(v),cam.w,cam.h,True)[0]
    weight=np.zeros(len(v))
    target=np.zeros(len(v))
    fixed=np.zeros(len(v),bool)
    fits={}
    for side in [-1,1]:
        ids,f=remap(v,q,side)
        here=v[ids]
        charts=[prepare(here,f,side,a,prior,opt) for a in opt['axis_deg']+opt['held_deg']]
        train=charts[:len(opt['axis_deg'])]
        values,confidence=map(np.stack,zip(*(op(here,normals[ids]) for _,op,_ in train)))
        y,w=robust_combine(values,confidence,opt['consensus_mm'])
        safety_weight,fixed[ids]=safety(cam,photo,temple,here,side)
        weight[ids]=safety_weight*w
        target[ids]=opt['cap_mm']*np.tanh(opt['strength']*y/opt['cap_mm'])
        fits[side]=ids,charts
    displacement=cartilage.integrate(v,q,target,weight,opt['bending_mm4'],opt['smoothing_mm2'])
    final,step=limit_step(rest,v,q,normals*displacement[:,None])
    detail=[]
    for side,(ids,charts) in fits.items():
        for index,(stat,_,test) in enumerate(charts):
            new=test(final[ids])
            detail.append(dict(**stat,side=side,held=index>=len(opt['axis_deg']),final=new,
                      ratio=new['slope_mae']/stat['initial']['slope_mae']))
    def fine(w,n,f,uv):
        out=np.zeros(len(w),'f')
        for side,(_,charts) in fits.items():
            ids=np.flatnonzero((abs(w-[side*71.,8.,2.])<[26.,45.,39.]).all(1))
            values,supports=map(np.stack,zip(*(op(w[ids],n[ids],True) for _,op,_ in charts[:len(opt['axis_deg'])])))
            z,c=robust_combine(values,supports,opt['consensus_mm']*.45)
            mask,_=safety(cam,photo,temple,w[ids],side)
            out[ids]=opt['high_peak_mm']*np.tanh(z/.28)*c*mask
        return out
    movement=np.linalg.norm(final-v,axis=1)
    summary=dict(step=step,locked_peak_mm=movement[fixed].max(initial=0.),peak_mm=movement.max(),
                 active=(weight>.001).sum(),charts=detail,units='mm',
                 p90_mm=np.percentile(movement[weight>.1],90))
    return final,fine,summary


def proposal(parent,folder,cfg,view):
    """Transfer relative relief of four oblique Artec generic ear charts to unobserved areas only. Validate on two additional views and lock frontal photo and temple contacts."""
    from .anchor import proposal as seat
    from .generate_textures import load_level
    from .registered_variant import apply
    rest,_,q,_=load_level(0,1)
    candidate,extra,info=solve(parent,rest,q,restore(CP/'03_relief')[0].cameras[0])
    check=apply(parent,folder,cfg,rest,candidate,extra)
    hair=seat(parent,folder,cfg,view)
    contacts=hair['diagnostics']
    if any(x['after']['unattached'] or x['after']['submerged_tips'] for x in contacts.values()):
        raise ValueError('Detached strand after concha refinement')
    cfg['quality']=OPT['samples']
    return dict(options=OPT,prior=info,sculpt=check,groom=contacts)


def criterion(parent,folder,before,after):
    from .complexion import consistency
    match=consistency(parent,folder,before,after,['skin'])
    info=read(folder/'changes.json')['updates']['prior']
    test=[k['ratio'] for k in info['charts'] if k['held']]
    guard=OPT['guard']
    ok=(max(test)<guard['slope'] and info['locked_peak_mm']<.0001 and
        match['dino'][1]<match['dino'][0]*guard['dino'] and
        match['aligned'][1]>match['aligned'][0]-guard['identity_delta'] and
        match['delta_e'][1,0]<match['delta_e'][0,0]+guard['skin_delta'])
    return bool(ok),dict(held_scan_relative_slope=test,
             caveat='Generic ear prior only. No subject lateral observations.',**match)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    search(sys.modules[__name__],'incident','pinna','p108_concha','left90 right90 left45 right45 front')
