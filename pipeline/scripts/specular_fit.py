"""Estimate spectral source powers for reflective eyewear from Cycles measurements."""
import numpy as np
import cv2 as cv
from .transport import LUMA
from .wet_reflections import coating,physical
from .irradiance import display,pseudo_huber
from .window_fit import project


def grid(reflection,tint,roughness):
    if not (.05<=reflection<=.72 and .004<=roughness<=.05 and len(tint)==3
            and min(tint)>=.45 and max(tint)<=1.):
        raise ValueError('Coating trial outside the prescribed physical bracket')
    return dict(reflection=reflection,tint=list(tint),roughness=roughness)


def response(p,d,kind,cosine,card,reflection):
    """Finite aperture visibility in the measured outgoing direction of each bounced ray."""
    uv=project(p,d,card)
    fringe=np.array([.00084,.00171,.0045])[kind]
    half=np.asarray(card['size'])*(.5-card['mullion'])
    inside=np.clip(.5+(half[None]-np.abs(uv))/(2.*fringe[:,None]),0.,1.)
    trans=np.where(kind==2,.895,np.where(kind==1,.918,1.))
    base=np.where(kind==2,.02472,.03685*reflection)
    fresnel=base+(1.-base)*np.clip(1.-cosine,0.,1.)**5
    return np.nan_to_num(inside.prod(1))*trans*fresnel


def conv(x,s):
    return cv.GaussianBlur(x,(0,0),s,borderType=cv.BORDER_REFLECT)


def moments(x,w,px):
    support=(w>0.).astype('d')
    low=3.54*px
    high=.69*px
    ld=np.maximum(.006,conv(support,low))
    hd=np.maximum(.006,conv(support,high))
    mid=support*(x-conv(support*x,low)/ld)
    field=conv(mid,high)/hd-.007
    # Soft threshold, with a differentiable knee at the noise floor.
    mag=np.sqrt(field**2+.0014**2)
    value=.5*(field+mag)
    def transpose(grad):
        d=grad*(.5+.5*field/mag)/hd
        b=conv(d,high)*support
        return b-support*conv(b/ld,low)
    return value,transpose


def positive(x,w,px):
    return moments(x,w,px)[0]


def glare(x,target,w,px):
    value,back=moments(x,w,px)
    mass=w/max(1.e-10,w.sum())
    loss,deriv=pseudo_huber(value-target,mass,.021)
    # Gradient of a smooth high-percentile statistic. It prevents the very
    # sparse peaks from disappearing into a low average photo error.
    for k,weight in ((2,.19),(4,.047)):
        def scale(p):
            return (np.sum(mass*p**k)+.002**k)**(1./k)
        a,b=scale(value),scale(target)
        loss+=.5*weight*(a-b)**2
        deriv+=weight*(a-b)*mass*(value/a)**(k-1)
    return loss,back(deriv)


def spectral(raw,tissues):
    return physical(raw,tissues)


def solve_power(x,data,damp,amount):
    """Differentiate both positive edge strength and per-channel transport."""
    base,g=coating(x,data,damp)
    power=x.reshape(-1,3)
    cfg=data['camera']
    flux=data['origin']+np.einsum('hwci,ic->hwc',data['basis'],power-data['w0'])
    rgb,slope=display(flux,cfg['gamma'],cfg['exposure'])
    w=data['cores']*(data['w']>0.)
    px=data['px']
    target=data.get('highlight')
    if target is None:
        target=positive(data['target']@LUMA,w,px)
    score,dy=glare(rgb@LUMA,target,w,px)
    grad=np.einsum('hwci,hwc->ic',data['basis'],dy[:,:,None]*LUMA*slope)
    return base+amount*score,g+amount*grad.ravel()


def compress(data):
    mask=data['w']>0.
    margin=round(data['px']*16.)+3
    reach=lambda s:np.flatnonzero(cv.dilate(s.astype('u1')[None],np.ones((1,2*margin+1),'u1')))
    rows,columns=reach(mask.any(1)),reach(mask.any(0))
    if len(rows)<1 or len(columns)<1:
        raise ValueError('No visible wet interface')
    cut=np.ix_(rows,columns)
    out=dict(data,**{key:data[key][cut].astype('d') for key in ('origin','basis','target','cores','w')})
    out['highlight']=positive(out['target']@LUMA,out['cores']*(out['w']>0.),out['px'])
    return out


def optimize(data,job,obs,settings,tests,iterations):
    from scipy.optimize import minimize
    lamps=len(job['old'])+len(job['added'])
    bounds=[(0.,settings['max_radiance']/settings['level'])]*(lamps*3)
    for tissue in job['tissue']:
        bounds.extend([tuple(settings[tissue.split('.')[0].lower()+'_bounds'])]*3)
    pair=compress(dict(data,cores=np.sum(obs['cores'],axis=0)))
    x0=data['w0'].ravel()
    for ridge,amount in tests:
        result=minimize(solve_power,x0,args=(pair,ridge,amount),jac=True,method='L-BFGS-B',
                bounds=bounds,options=dict(maxiter=iterations,ftol=1.1e-10,gtol=1.e-8,maxcor=18))
        if not np.isfinite(result.fun):
            raise ValueError('Unreliable source fit')
        yield result.x.reshape(-1,3),dict(ridge=ridge,glare=amount,iterations=result.nit,objective=result.fun,
                                    termination=str(result.message))
