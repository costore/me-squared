"""Reconstruct a nonnegative far-field light with one radiance for all path types."""
from . import incident_aim as a
from .common import ROOT,CP,OUT,digest,read,write
from .journal import signature
import numpy as np
import cv2 as cv
from scipy.optimize import minimize

OPT=read(ROOT/'configs/sky-fit.json')
PAGE=a.il.INDEX/'fitted'
WORK=CP/'rehearsal/sky-fit'


def bank(count,widths):
    """Spherical Gaussians on a fixed Fibonacci sphere, each with a total of pi steradians."""
    if count<8 or not widths or not all(3.<x<75. for x in widths):
        raise ValueError('Finite angular widths required')
    idx=np.arange(count)
    z=1.-2.*(idx+.5)/count
    theta=np.pi*(3.-np.sqrt(5.))*idx
    r=np.sqrt(1.-z*z)
    centers=np.column_stack((r*np.cos(theta),r*np.sin(theta),z))
    return np.concatenate([np.column_stack((centers,np.full(count,1./np.deg2rad(w)**2))) for w in widths])


def lobes(v,source):
    if (v.ndim!=2 or v.shape[1]!=3 or source.ndim!=2 or source.shape[1]!=4
        or not np.allclose(np.linalg.norm(v,axis=1),1.,atol=4.e-6)
        or not np.allclose(np.linalg.norm(source[:,:3],axis=1),1.,atol=4.e-6)
        or not np.isfinite(source).all() or source[:,3].min()<=0.):
        raise ValueError('Expected spherical coordinates')
    k=source[:,3]
    return np.exp((v@source[:,:3].T-1.)*k[None,:])*(k/(-2.*np.expm1(-2.*k)))[None,:]


def render(source,energy,shape):
    h,w=shape
    if (energy.shape!=(len(source),3) or not np.isfinite(energy).all() or energy.min()<0.
           or min(shape)<8):
        raise ValueError('Nonnegative radiation in every channel required')
    alive=np.any(energy>0.,axis=1)
    if not alive.any():
        raise ValueError('Unlit room')
    image=np.empty((h,w,3),np.float32)
    phi=np.pi*(1.-(np.arange(w)+.5)*2./w)
    for i in range(0,h,OPT['block']):
        t=np.pi*(np.arange(i,min(i+OPT['block'],h))+.5)/h
        xyz=np.stack([np.outer(np.sin(t),np.cos(phi)),np.outer(np.sin(t),np.sin(phi)),
                      np.cos(t)[:,None]*np.ones((1,w))],axis=2)
        bases=lobes(xyz.reshape(-1,3),source[alive])
        image[i:i+len(t)]=(bases@energy[alive]).reshape(len(t),w,3)
    return image


def solve(irradiance,lenses,reference,fit,profile):
    if (irradiance.ndim!=3 or irradiance.shape[:2]!=reference.shape or reference.shape[1]!=3
        or lenses.ndim!=2 or lenses.shape[1]!=irradiance.shape[2] or lenses.shape[0]<24
        or fit.dtype!=bool or fit.shape!=(len(reference),) or fit.sum()<40 or (~fit).sum()<16
        or not np.isfinite(reference[fit]).all() or np.min(reference[fit])<=0 or min(irradiance.min(),lenses.min())<0
        or not np.isfinite(lenses).all() or not np.isfinite(irradiance).all()):
        raise ValueError('Incompatible sensor and incident distributions')
    t=reference[fit].astype(float)
    n=t.shape[0]
    mat=np.ascontiguousarray(irradiance[fit].reshape(n*3,-1),float)
    m=mat.shape[1]
    rays=np.ascontiguousarray(lenses,float)
    eye=np.array([.2126,.7152,.0722])
    channel=np.array([.25,.53,.22])
    divisor=t+OPT['base']
    limit=OPT['max_colour_shift']
    scale=OPT['outlier']
    def cost(z):
        x,g=z[:-3],z[-3:]
        incoming=(mat@x).reshape(-1,3)
        delta=(incoming*g-t)/divisor
        huber=np.sqrt(1.+(delta/scale)**2)
        loss=scale**2*np.mean((huber-1.)@channel)
        dy=channel*delta/huber/(divisor*n)
        dx=mat.T@(dy*g).reshape(-1)
        dg=np.sum(incoming*dy,0)
        # One white balance and one incident field. No lights disabled for
        # reflection, refraction, or transmission rays.
        power=profile['energy']
        loss+=power*(x@x)+OPT['penalty']*np.sum(x)
        dx+=2.*power*x+OPT['penalty']
        glint=rays@x
        y=glint*(g@eye)
        high=np.maximum(0.,y-profile['floor'])
        charge=profile['reflect']*y+profile['excess']*high
        loss+=.5*(profile['reflect']*(y@y)+profile['excess']*(high@high))/len(y)
        dx+=rays.T@charge*((g@eye)/len(y))
        dg+=eye*((glint@charge)/len(y))
        loss+=.003*np.sum((g-1.)**2)+.03*(g@eye-1.)**2
        dg+=.006*(g-1.)+.06*eye*(g@eye-1.)
        return float(loss),np.r_[dx,dg]
    init=np.r_[np.full(m,1./m),np.ones(3)]
    bounds=[(0.,OPT['max_angular_power'])]*m+[(1.-limit,1.+limit)]*3
    res=minimize(cost,init,jac=True,method='L-BFGS-B',bounds=bounds,
       options=dict(maxiter=OPT['iterations'],ftol=1e-12,gtol=1e-8,maxcor=14))
    energy=res.x[:-3,None]*res.x[None,-3:]
    expected=(mat@res.x[:-3]).reshape(-1,3)*res.x[None,-3:]
    if not np.isfinite(energy).all() or energy.min()<0 or np.min(expected)<=0:
        raise ValueError('Non-physical illumination')
    diff=abs(np.log(expected/t))@eye
    return dict(energy=energy.tolist(),tint=res.x[-3:].tolist(),score=float(res.fun),message=str(res.message),
          iterations=int(res.nit),converged=bool(res.success),mae=float(np.mean(abs(expected-t))),
          fit=float(.63*np.median(diff)+.37*np.quantile(diff,.85)),peak=float((rays@energy@eye).max()))


def calibrate():
    from . import incident_turn as turn
    base,lab,guide=a.probes()
    path=base/'points.npz'
    meta=dict(body=digest(path),direction=digest(lab/'directions.npz'),parameters=OPT,
        code=digest(__file__),visibility=digest(ROOT/'scripts/incident_aim.py'),
        surface=digest(ROOT/'scripts/window_transport.py'))
    root=WORK/signature(None,meta,[])[:16]
    root.mkdir(parents=True,exist_ok=True)
    note=root/'settings.json'
    if not note.exists():
        with np.load(path) as raw:
            data={k:raw[k] for k in raw}
        field=a.fit_matrix(data)
        source=bank(OPT['rays'],OPT['widths'])
        samples=lobes(a.wt.directions(a.wt.OPT['rows'],a.wt.OPT['columns']),source).astype('f')
        mirror=lobes(np.vstack(guide),source)
        irradiance=np.stack([x@samples for x in field],axis=1)
        table={}
        for mode,opt in OPT['profiles'].items():
            trial=solve(irradiance,mirror,data['reference'],data['fit'],opt)
            energy=np.array(trial['energy'])
            radiance=render(source,energy,OPT['grid'])
            env=root/(mode+'.exr')
            if not cv.imwrite(str(env),np.ascontiguousarray(radiance[...,::-1])):
                raise IOError('Cannot save radiance')
            if not np.array_equal(cv.imread(str(env),-1)[:,:,::-1],radiance):
                raise ValueError('Changed radiance on EXR export')
            light=dict(file=str(env),sha256=digest(env),gain=1.,tint=[1.]*3,
                rotation=np.eye(3).tolist(),yaw=0.,angles=[0.]*3)
            table[mode]=dict(fit=trial,illumination=light,range=[float(radiance.min()),float(radiance.max())])
            print('Estimated',mode,trial['fit'],trial['mae'],trial['peak'],trial['message'],flush=True)
        write(note,dict(request=meta,directions=source.tolist(),profiles=table))
    rec=read(note)
    if rec['request']!=meta or any(digest(q['illumination']['file'])!=q['illumination']['sha256']
                for q in rec['profiles'].values()):
        raise ValueError('Stale light map')
    write(PAGE/'analytic.json',dict(source=note.relative_to(ROOT),sha=digest(note),
           fit={k:dict(error=q['fit']['fit'],max_reflection=q['fit']['peak'],iterations=q['fit']['iterations'],
           converged=q['fit']['converged'],range=q['range']) for k,q in rec['profiles'].items()}))
    return base,root,rec


def test_exposure():
    from . import incident_turn as turn
    cv.setNumThreads(2)
    base,root,rec=calibrate()
    def expose(name,stage,source):
        asset=turn.capture(root/'renders',name,stage,source,digest(root/'settings.json'),OPT[stage])
        return a.il.inspect(asset,base)
    trials={'control':None,**{k:v['illumination'] for k,v in rec['profiles'].items()}}
    pilots={k:expose(k,'pilot',src) for k,src in trials.items()}
    write(PAGE/'pilot.json',pilots)
    choice=turn.select(pilots,list(rec['profiles']))
    prior=expose('control','held',None)
    original=expose(choice,'held',trials[choice])
    wb=expose(choice+'_wb','held',a.il.corrected(pilots[choice]))
    held={'control':prior,choice:original,choice+'_wb':wb}
    approved=[k for k,r in held.items() if a.il.better(prior['observed'],r['observed'])]
    write(PAGE/'held.json',dict(analytic=digest(PAGE/'analytic.json'),scout=digest(PAGE/'pilot.json'),
        preferred=choice,held=held,approved=approved))
    print('Free field',choice,approved,flush=True)
    return held


if __name__=='__main__':
    test_exposure()
