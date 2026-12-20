"""Fit position, optical diameter and reflectance of whiskers or brows in one model."""
import numpy as np
from numba import njit
from .common import CP,ROOT,read,write,digest
from .strand_bundle import _basis,quadrature,extinction,residual,cast
from .transport import LUMA

WORK=CP/'feedback'
OPT=read(ROOT/'configs/strand-balance.json')


class Weak(ValueError):
    pass


@njit(cache=True)
def _render(ids,sites,z,maps,inverse):
    """The same quadrature and cubic kernel in projection and its transpose."""
    _,h,w=maps.shape
    grad=np.zeros_like(z)
    for i in range(len(ids)):
        k=ids[i]
        m,t=sites[i,2],sites[i,3]
        x=sites[i,0]+t*z[k,0]
        y=sites[i,1]+t*z[k,1]
        w0=m*z[k,2]
        dye=z[k,3]
        ix,iy=int(np.floor(x)),int(np.floor(y))
        for j in range(max(0,iy-1),min(h,iy+3)):
            ky,dy=_basis(y-j)
            for l in range(max(0,ix-1),min(w,ix+3)):
                kx,dx=_basis(x-l)
                if inverse:
                    g=maps[0,j,l]+dye*maps[1,j,l]
                    grad[k,0]+=g*t*w0*dx*ky
                    grad[k,1]+=g*t*w0*kx*dy
                    grad[k,2]+=g*m*kx*ky
                    grad[k,3]+=maps[1,j,l]*w0*kx*ky
                else:
                    q=w0*kx*ky
                    maps[0,j,l]+=q
                    maps[1,j,l]+=q*dye
    return grad


def integrate(coded,x,shape):
    maps=np.zeros((2,*shape),'d')
    _render(*coded,x,maps,False)
    return maps


def mean_opacity(tau):
    """Mean transmission over a ray interval, including its transparent limit."""
    u=np.maximum(tau,1.e-4)
    f=-np.expm1(-u)/u
    slope=(np.exp(-u)-f)/u
    return (np.where(tau<1.e-4,1.-tau*.5+tau*tau/6.,f),
            np.where(tau<1.e-4,-.5+tau/3.,slope))


def objective(model,x,opt=OPT):
    t,dye=integrate(model['coded'],x,model['base'].shape)
    f,df=mean_opacity(t)
    light=np.exp(-t)
    dark=model['absorption']
    clear=model['reflectance']
    delta=(model['base']-model['photo']+dark*(light-np.exp(-model['tau']))+clear*dye*f)
    loss,grad=residual(delta,model['weight'],model['px'],opt)
    adj=grad[None]*np.stack((clear*dye*df-dark*light,clear*f))
    jac=_render(*model['coded'],x,adj,True)
    shrink=x-[0.,0.,1.,0.]
    ridge=shrink*opt['fit']['penalty']
    return loss+.5*np.sum(shrink*ridge),jac+ridge


def prediction(tau,a,b,test):
    r,c=test
    amount=np.exp(-r*tau)
    return a*(amount-np.exp(-tau))+b*c*(1.-amount)


def calibrate(tau,images,settings,px,opt=OPT):
    """Local least squares for extinction and positive return in mixed cover."""
    import cv2 as cv
    if (images.shape!=(len(settings),*tau.shape) or not np.allclose(settings[0],[1.,0.])
            or np.any(tau<0.) or np.linalg.matrix_rank(np.array(settings)-[1.,0.])<2):
        raise ValueError('Incompatible response plates')
    r,c=np.asarray(settings)[:,:,None,None].transpose(1,0,2,3)
    light=np.exp(-r*tau)
    d=light-light[0]
    v=(1.-light)*c
    diff=images-images[0]
    def sum_at(mat):
        return cv.GaussianBlur(mat.sum(0),(0,0),px*opt['sigma'])
    dd=sum_at(d*d)+opt['regularize'][0]
    dv=sum_at(d*v)
    vv=sum_at(v*v)+opt['regularize'][1]
    dy=sum_at(d*diff)
    vy=sum_at(v*diff)
    det=dd*vv-dv*dv
    return (np.clip((vv*dy-dv*vy)/det,-.46,1.),
            np.clip((dd*vy-dv*dy)/det,0.,2.6))


def apply(p,r,c,ids,x,amount,cam):
    if np.isscalar(amount):
        amount=[amount]*3
    move,width,dye=amount
    a,b,h=p.copy(),r.copy(),c.copy()
    a[ids]=cast(cam,a[ids],move*x[:,:2])
    b[ids]*=1.+width*(x[:,2,None]-1.)
    h[ids]+=dye*x[:,3]
    if (b.min()<=0 or b.max()>.098 or h.min()<-.000001 or h.max()>1.000001 or
            not all(np.isfinite(z).all() for z in (a,b,h)) or not np.array_equal(a[:,0],p[:,0])):
        raise ValueError('Unexpected anchor, shaft diameter or tint')
    return a,b,np.clip(h,0.,1.)


def extent(cam,p,signal,key,opt=OPT):
    from .tufts import normalized
    setting=opt[key]
    max_mm=np.minimum(setting['span_mm'],setting['fraction']*np.linalg.norm(p[:,-1]-p[:,0],axis=1))
    depth=cam.depth(p[:,-1])
    direction=cam.project(p[:,[0,-1]])
    along=normalized(direction[:,1]-direction[:,0])
    across=np.c_[-along[:,1],along[:,0]]
    scale=np.minimum(1.,signal)*max_mm*cam.f/depth
    return np.stack((across,setting['rate']*along),1)*scale[:,None,None]


def recover(model,basis,low,high,c,opt=OPT):
    from scipy.optimize import minimize
    n=len(c)
    if np.any(high<1.) or np.any(low>1.) or np.any(low<=0.) or np.any(c<0.) or np.any(c>1.):
        raise ValueError('Unattainable shaft bounds')
    def unpack(v):
        change=v.reshape(n,4)
        return np.c_[np.einsum('ij,ijk->ik',change[:,:2],basis),1.+change[:,2]*.64,change[:,3]*.2]
    def evaluate(v):
        x=unpack(v)
        value,grad=objective(model,x,opt)
        ret=np.c_[np.einsum('ik,ijk->ij',grad[:,:2],basis),.64*grad[:,2],.2*grad[:,3]]
        return value,ret.ravel()
    t=np.full(n,.899)
    # Project the common box to feasible doses, including the largest proof.
    limit=np.stack(opt['doses']).max(0)
    lower=np.maximum(-opt['limit_tone'],-c/limit[2])
    upper=np.minimum(opt['limit_tone'],(1.-c)/limit[2])
    lo=np.c_[-t,-t,(low-1.)/.64,lower/.2]
    hi=np.c_[t,t,(high-1.)/.64,upper/.2]
    x=np.zeros(n*4)
    initial=evaluate(x)[0]
    job=minimize(evaluate,x,method='L-BFGS-B',jac=True,bounds=np.c_[lo.ravel(),hi.ravel()],
                 options=dict(maxiter=opt['fit']['steps'],maxcor=13,ftol=5.e-9,gtol=5.e-7))
    if not np.isfinite(job.fun) or job.fun>initial:
        raise Weak('No descent in the physical hair model')
    act=unpack(job.x)
    return act,dict(steps=job.nit,converged=job.success,termination=str(job.message),initial=initial,final=job.fun,
           active=n,pixels=np.quantile(np.linalg.norm(act[:,:2],axis=1),[.5,.95,1.]),
           calibre=np.quantile(act[:,2],[.05,.5,.95]),tint=np.quantile(act[:,3],[.05,.5,.95]))


def solve(ctx,model,opt=OPT):
    ids=ctx['ids']
    p=ctx['p'][ids]
    setting=opt[ctx['key']]
    extent_px=extent(ctx['cam'],p,np.minimum(1.,ctx['mass']*1.6),ctx['key'],opt)
    lo,hi=setting['width']
    upper=np.minimum(hi,opt['max_width_mm']/ctx['r'][ids].max(1))
    upper=np.maximum(1.,upper)
    return recover(model,extent_px,np.full(len(ids),lo),upper,ctx['c'][ids],opt)
