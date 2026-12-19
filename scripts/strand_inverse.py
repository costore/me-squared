"""Differentiable coverage of cubic-blurred, subpixel hair shafts with a measured optical response."""
import math
import numpy as np
import cv2 as cv
from numba import njit
from scipy.optimize import minimize,nnls


@njit(cache=True,inline='always')
def _cubic(t):
    a=abs(t)
    sign=-1. if t<0. else 1.
    if a<1.:
        return 2./3.-a*a+.5*a*a*a,sign*(-2.*a+1.5*a*a)
    if a<2.:
        r=2.-a
        return r**3/6.,-.5*sign*r*r
    return 0.,0.


@njit(cache=True)
def splat(xy,mass,h,w):
    img=np.zeros((h,w))
    for i in range(len(xy)):
        for j in range(xy.shape[1]):
            area=mass[i,j]
            if area<1.e-10:
                continue
            x,y=xy[i,j]
            l,t=math.floor(x)-1,math.floor(y)-1
            for v in range(max(0,t),min(h,t+4)):
                a=area*_cubic(y-v)[0]
                for u in range(max(0,l),min(w,l+4)):
                    img[v,u]+=_cubic(x-u)[0]*a
    return img


@njit(cache=True)
def backward(xy,mass,gradient):
    h,w=gradient.shape
    d=np.zeros_like(xy)
    m=np.zeros_like(mass)
    for i in range(len(xy)):
        for j in range(xy.shape[1]):
            x,y=xy[i,j]
            area=mass[i,j]
            l,t=math.floor(x)-1,math.floor(y)-1
            da=0.
            dx=0.
            dy=0.
            for v in range(max(0,t),min(h,t+4)):
                a,b=_cubic(y-v)
                for u in range(max(0,l),min(w,l+4)):
                    f,g=_cubic(x-u)
                    adj=gradient[v,u]
                    da+=a*f*adj
                    dx+=a*g*adj
                    dy+=b*f*adj
            m[i,j]=da
            d[i,j,0]=dx*area
            d[i,j,1]=dy*area
    return d,m


@njit(cache=True)
def move(points,mass,t,controls):
    result=np.empty_like(points)
    value=np.empty_like(mass)
    for i,x in enumerate(controls):
        for j,a in enumerate(t):
            for k in range(2):
                result[i,j,k]=points[i,j,k]+(1.-a)*x[k]+a*x[k+2]+4*a*(1.-a)*x[k+4]
            value[i,j]=mass[i,j]*(1.+x[6])
    return result,value


@njit(cache=True)
def adjoint(t,mass,dp,dm):
    grad=np.zeros((len(mass),7))
    for i in range(len(mass)):
        for j,a in enumerate(t):
            for k in range(2):
                v=dp[i,j,k]
                grad[i,k]+=v*(1.-a)
                grad[i,k+2]+=v*a
                grad[i,k+4]+=4.*a*(1.-a)*v
            grad[i,6]+=dm[i,j]*mass[i,j]
    return grad


def gaussian(f,s):
    if s<=.003:
        return f
    r=max(1,int(np.ceil(3.2*s)))
    return cv.GaussianBlur(f,(2*r+1,2*r+1),s,borderType=cv.BORDER_CONSTANT)


def apply(field,response,scale):
    return sum(gain*gaussian(field,width*scale)
               for gain,width in zip(response,(0.,1.144,3.61)) if abs(gain)>1.e-8)


def improve(p,w,t,weight,goal,train,response,opt,scale=1.,held=None):
    p,w=np.ascontiguousarray(p,'d'),np.ascontiguousarray(w,'d')
    goal=np.ascontiguousarray(goal,'d')
    h,b=goal.shape
    train=train.astype('d')
    if held is None:
        held=1.-train
    if not len(p) or np.sum(train)<20. or np.sum(response)<=0.:
        raise ValueError('Insufficient visible data for a guide fit')
    initial=splat(p,w,h,b)
    loss_scale=opt['robust']
    extent,tip,curve,width=opt['limits']
    size=np.array([extent,extent,tip,tip,curve,curve,width],float)*scale
    size[6]=width
    radius=weight[:,None]*size
    reg=opt['pressure']*np.array(opt['penalty'])[None,:]
    terms=[]
    for band,gain in zip(opt['grid'],opt['weight']):
        band*=scale
        v=gaussian(train,band)
        terms.append((band,gain,1./np.maximum(.067,v)))
    def adjusted(parameters):
        s=parameters.reshape(-1,7)
        u=np.tanh(s)
        v=u*radius
        a,m=move(p,w,t,v)
        residual=apply(splat(a,m,h,b)-initial,response,scale)-goal
        return s,u,v,a,m,residual
    def cost(parameters):
        s,u,v,a,m,residual=adjusted(parameters)
        d=np.zeros_like(train)
        value=0.
        support=residual*train
        for length,gain,normalization in terms:
            measured=gaussian(support,length)*normalization
            denom=np.hypot(measured,loss_scale)
            value+=gain*loss_scale*np.sum(train*(denom-loss_scale))
            source=gain*loss_scale*train*measured*normalization/denom
            d+=gaussian(source,length)
        d=apply(d*train,response,scale)
        scale_d=adjoint(t,w,*backward(a,m,d))
        grad=scale_d*radius*(1.-u*u)
        value+=.5*np.sum(reg*s*s)
        grad+=reg*s
        diff=s[:,:2]-s[:,2:4]
        value+=.5*opt['drag']*np.sum(diff**2)
        grad[:,:2]+=opt['drag']*diff
        grad[:,2:4]-=opt['drag']*diff
        return float(value),grad.ravel()
    zero=np.zeros(7*len(p))
    before=cost(zero)[0]
    out=minimize(cost,zero,method='L-BFGS-B',jac=True,
                  options=dict(maxiter=opt['iterations'],ftol=4.e-7,gtol=2.e-5,maxcor=7))
    if not np.isfinite(out.x).all() or out.fun>before+1.e-7:
        raise ValueError('Spatial guide fit did not decrease the calibrated objective')
    _,_,result,_,_,residual=adjusted(out.x)
    def mean(d,a):
        return float(np.sum(abs(d)*a)/max(1.e-6,np.sum(a)))
    return result,dict(iterations=out.nit,termination=str(out.message),initial_loss=before,final_loss=out.fun,
                old_mae=mean(goal,train),new_mae=mean(residual,train),
                old_held_mae=mean(goal,held),new_held_mae=mean(residual,held))


def quadrature(points,width,visibility,steps):
    """Evaluate line elements along cubic guide interpolation, with projected mass per element."""
    p=np.asarray(points,dtype='d')
    t=np.linspace(0.,1.,steps+1)
    n=p.shape[1]
    x=t*(n-1)
    k=np.minimum(n-2,x.astype(int))
    h=(x-k)[None,:,None]
    a,b,c,d=[p[:,np.clip(k+i,0,n-1)] for i in (-1,0,1,2)]
    node=b+.5*h*(c-a+h*((2.*a-5.*b+4.*c-d)+h*(3.*(b-c)+d-a)))
    length=np.linalg.norm(node[:,1:]-node[:,:-1],axis=2)
    mid=(t[:-1]+t[1:])*.5
    first=np.floor(mid*(n-1)).astype(int)
    df=mid*(n-1)-first
    def interpolate(x):
        return x[:,first]*(1.-df)+x[:,first+1]*df
    return .5*(node[:,1:]+node[:,:-1]),length*interpolate(width)*interpolate(visibility),mid


def measure(density,observed,training,scale):
    """Use non-negative regression to separate coverage, local occlusion and broader shadows."""
    feature=np.stack([gaussian(density,band*scale) for band in (0.,1.144,3.61)],2)
    ys,xs=np.nonzero(training>.132)
    hold=((xs//5+2*(ys//5))%11==4)
    positions=(ys,xs)
    raw=feature[positions]
    goal=observed[positions]
    weight=training[positions]
    norm=(raw[:,-1]+.1)**-.47
    if len(goal)<80 or np.sum(raw)<.061 or not (hold.sum() and (~hold).sum()):
        raise ValueError('Insufficient illuminated fibres')
    gain=np.zeros(3)
    robust=np.ones_like(weight)
    for _ in range(5):
        w=np.sqrt(weight*norm*robust*(~hold))
        gain=nnls(raw*w[:,None],goal*w)[0]
        error=raw@gain-goal
        robust=1./np.hypot(1.,error/.196)
    rel=np.sqrt(np.average(error[hold]**2,weights=weight[hold])/max(.000001,np.average(goal[hold]**2,weights=weight[hold])))
    return gain,dict(gain=gain,sites=int(hold.sum()),error_ratio=rel,
                contrast_ratio=np.std(raw[hold]@gain)/max(.00001,np.std(goal[hold])))


def reproject(p,r,normal,cam,change,max_radius):
    """Intersect a shifted root ray with the fitted tangent plane. Tips keep relative camera depth."""
    t=np.linspace(0.,1.,p.shape[1])
    xy=cam.project(p)
    adjusted,unused=move(xy,np.ones_like(r),t,change)
    base=p[:,0]
    from_eye=cam.unproject(adjusted[:,0],1.)-cam.origin
    denom=np.sum(from_eye*normal,axis=1)
    depth=np.sum((base-cam.origin)*normal,axis=1)/np.where(abs(denom)<1.e-5,1.,denom)
    delta=depth-cam.depth(base)
    shift=np.where(abs(denom)>.07,delta,0.)
    pts=cam.unproject(adjusted,cam.depth(p)+shift[:,None])
    # Preserve natural length; large per-point length changes can arise at grazing angles.
    a=np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)
    b=np.linalg.norm(np.diff(pts,axis=1),axis=2).sum(1)
    factor=np.clip(b,.806*a,1.201*a)/np.maximum(.00001,b)
    fitted=pts[:,:1]+(pts-pts[:,:1])*factor[:,None,None]
    safe=(np.linalg.norm(fitted[:,0]-base,axis=1)<1.48)&(abs(denom)>.085)
    updated=np.where(safe[:,None,None],fitted,p)
    gauge=r*np.where(safe[:,None],1.+change[:,6:7],1.)
    return updated,np.minimum(gauge,np.maximum(r,max_radius))


def desired(source,current,training,scale,share):
    # The immutable bare exposure is only used to measure transport. The
    # residual is a ratio of current to desired intensity, in optical-depth units.
    from .regions import blur
    delta=.77*np.tanh(np.log((current+.042)/(source+.042))/.77)
    def low(s):
        return blur(delta*training,s*scale)/np.maximum(.01,blur(training,s*scale))
    mid=low(2.38)
    broad=low(11.)
    return delta-.244*(mid-broad)-(1.-share)*broad


def support(view,key):
    from .filament_fit import decision_mask
    from .shear import region
    if key=='scalp':
        return region(view)[1]
    return decision_mask(view,key)


def spatial_fit(geom,images,points,width,pigment,key,mask,px,options):
    from .raster import sample
    from .regions import smooth
    cam,z,n=geom
    opt=options[key]
    photo,render,skin=images
    ys,xs=np.where(mask>.055)
    margin=round(9+11.*px)
    origin=np.array([max(0,xs.min()-margin),max(0,ys.min()-margin)])
    box=np.s_[origin[1]:ys.max()+margin+1,origin[0]:xs.max()+margin+1]
    scale=np.clip(px,.61,2.2)
    shape=photo[box].shape
    xy=cam.project(points)
    depth=cam.depth(points)
    base=sample(n,xy[:,0])
    eye_to_root=cam.origin-points[:,0]
    cosine=(eye_to_root*base).sum(1)/np.linalg.norm(eye_to_root,axis=1)
    visible=smooth((sample(z,xy)-depth+.147)/.226)*sample(mask,xy)
    if key=='scalp':
        # The back of the buzz cut may be visible only through the silhouette.
        # A single projected highlight cannot re-root it on the forehead.
        weight=smooth((cosine-.084)/.231)
    else:
        weight=smooth((cosine-.18)/.283)
    dark=smooth((.38-pigment)/.275)
    area=(visible.max(1)*weight*dark)
    ids=np.flatnonzero(area>.081)
    if len(ids)<16:
        raise ValueError('Too few measured guides in '+key)
    c=xy[ids]-origin
    # Curves carry physical radius in mm. Projected widths use the recovered lens.
    w=width[ids]*2.*cam.f/depth[ids]
    guides,mass,t=quadrature(c,w,visible[ids]*dark[ids,None],opt['segments'])
    base_coverage=splat(guides,mass,*shape)
    cutoff=np.log((skin[box]+.042)/(render[box]+.042))
    gate=mask[box].astype('f')
    hardware=sample(z,xy[ids,0])<5000.
    gate*=smooth((np.minimum(photo[box],skin[box])+.03)/.12)
    yy,xx=np.ogrid[:shape[0],:shape[1]]
    hold=((yy//3+3*(xx//4))%9==2)
    region=gate*(~hold)
    base_gain,calib=measure(base_coverage,cutoff,region,scale)
    if base_gain.sum()<.003:
        raise ValueError('No optical signal from '+key)
    full_goal=desired(photo[box],render[box],region,scale,opt['color_share'])
    step=dict(options['loss'],**opt)
    gain=np.sqrt(np.clip(area[ids],0.,1.))*hardware
    result,measurements=improve(guides,mass,t,gain,full_goal,region,base_gain,step,scale,gate*hold)
    effective=result*opt['gain']
    adjusted,adjusted_radius=reproject(points[ids],width[ids],base[ids],cam,effective,opt['limit_mm'])
    p,r=points.copy(),width.copy()
    p[ids]=adjusted
    r[ids]=adjusted_radius
    # Log fitted and actual subpixel displacement, keeping the physical root constraint explicit.
    actual=cam.project(adjusted)-xy[ids]
    measure_rows=dict(guide_count=len(points),adjustable=int(len(ids)),
        shift_px=np.percentile(np.linalg.norm(actual,axis=-1),[10,50,90,99,100]),
        width_ratio=np.percentile(adjusted_radius[:,0]/width[ids,0],[1,10,50,90,99]),response=calib,
        expected=measurements)
    preview=move(guides,mass,t,effective)
    change=apply(splat(*preview,*shape)-base_coverage,base_gain,scale)
    diagnostics=dict(indices=ids,proposed=effective,shift=actual.astype('f'),target=full_goal.astype('f'),
         predicted=change.astype('f'),weight=gate,held=hold,origin=origin)
    return p,r,measure_rows,diagnostics
