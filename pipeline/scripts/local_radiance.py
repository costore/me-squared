"""Test local changes to the incident field with independent, unclipped Cycles exposures."""
import numpy as np
from . import radiance_scan as rs,incident_turn as turn
from .common import ROOT,OUT,CP,read,write,digest
from .journal import signature

OPT=read(ROOT/'configs/local-radiance.json')
PAGE=rs.PAGE/'local'
Y=np.array([.2126,.7152,.0722])


def move(dirs,coeff,axis):
    v=np.asarray(axis)
    if (v.shape!=(3,) or coeff.shape!=(len(dirs),3) or not np.isfinite(v).all() or
        not np.isfinite(coeff).all() or coeff.min()<0. or any(coeff.sum(0)<=0.)
        or dirs.shape[1]!=4 or not np.allclose(np.linalg.norm(dirs[:,:3],axis=1),1.)):
        raise ValueError('Invalid source tilt')
    value=coeff*np.exp(dirs[:,:3]@v)[:,None]
    value*=coeff.sum(0)/value.sum(0)
    return value


def valid(proofs):
    return len(proofs)>=len(OPT['probes']) and all(x['relative']<=rs.OPT['limit_relative']
                and x['p95']<=rs.OPT['limit_p95'] for x in proofs)


def calibrate(basis,white,dark,coeff):
    if (basis.shape[:2]!=white.shape or white.shape!=dark.shape or not np.isfinite(white).all()
            or not np.isfinite(dark).all() or dark.min()<0 or np.any(white.mean(1)<=dark.mean(1))):
        raise ValueError('Expected a dark frame and a reference under the same optics')
    pure=np.maximum(0.,basis-dark[:,:,None]/rs.OPT['base_intensity'])
    ctrl=rs.compose(pure,coeff)
    gain=((white-dark).mean(1)/np.maximum(.00001,ctrl.mean(1))).clip(*OPT['normalization'])
    template=pure*gain[:,None,None]
    return template,dict(range=[float(gain.min()),float(gain.max())],dark=float(dark.max()),
                         basic=rs.diff(ctrl+dark,white),model=rs.diff(rs.compose(template,coeff)+dark,white))


def predict(basis,coeff,dark):
    return rs.compose(basis,coeff)+dark


def low_order(dirs):
    x,y,z=dirs[:,:3].T
    return np.column_stack([x,y,z,1.68*x*y,1.68*x*z,1.68*y*z,x*x-y*y,1.5*z*z-.5])


def fit(source,dark,ref,train,lenses,base,dirs,parameters):
    from scipy.optimize import minimize
    if (source.shape[:2]!=ref.shape or ref.shape!=dark.shape or train.dtype!=bool or
       len(train)!=len(ref) or train.sum()<40 or (~train).sum()<12 or not np.isfinite(ref[train]).all()
       or lenses.shape[1]!=len(base) or min(lenses.min(),source.min(),base.min())<0.):
        raise ValueError('Unregistered physical transport')
    lam,rho,cap=parameters
    h=low_order(dirs)
    x=np.ascontiguousarray(source[train])
    target,offset=ref[train],dark[train]
    known=base.sum(0)
    margin=OPT['angular_limit']
    tint=OPT['gain_limit']
    def transform(q):
        f=margin*np.tanh(h@q[:-3]/margin)
        value=base*np.exp(f)[:,None]
        return value*(known*np.exp(q[-3:])/value.sum(0))
    def objective(q):
        coeff=transform(q)
        out=predict(x,coeff,offset)
        err=(out-target)/(target+OPT['floor'])
        tau=OPT['robust']
        loss=tau**2*np.mean((np.sqrt(1.+(err/tau)**2)-1.)@Y)
        reflect=np.maximum(0.,lenses@(coeff@Y)-cap)
        return float(loss+rho*np.mean(reflect**2)+lam*np.sum(q[:-3]**2)+.001*np.sum(q[-3:]**2))
    size=h.shape[1]+3
    res=minimize(objective,np.zeros(size),method='L-BFGS-B',bounds=[(-.67,.67)]*(size-3)+[(-tint,tint)]*3,
          options=dict(maxiter=OPT['max_iter'],ftol=1e-13,gtol=1.e-8))
    weights=transform(res.x)
    if not res.success or not np.isfinite(weights).all():
        raise ValueError('No stable local solution '+str(res.message))
    error=np.abs(np.log(predict(x,weights,offset)/target))@Y
    return dict(weights=weights.tolist(),variables=res.x.tolist(),peak=float((lenses@(weights@Y)).max()),
          estimate=float(.63*np.median(error)+.37*np.quantile(error,.85)),objective=float(res.fun),
          steps=int(res.nit),converged=bool(res.success))


def study(expose=True):
    from .production_batches import on
    rs.cv.setNumThreads(2)
    p,r,h=rs.setup()
    original=read(rs.PAGE/'summary.json')
    if (digest(r/'samples.npz')!=original['basis'] or original['input']!=digest(r/'basis.json') or
        r!=ROOT/original['root'] or digest(p/'points.npz')!=h['sensor']):
        raise ValueError('Uncalibrated illumination set')
    weights=np.asarray(h['fit'])
    dirs=np.asarray(h['directions'])
    with np.load(p/'points.npz') as pts:
        xy,train,ref=pts['pixels'],pts['fit'],pts['reference']
    with np.load(r/'samples.npz') as z:
        transport=z['transport']
        white=z['control']
    records={}
    def capture(k,v):
        rgb,records[k]=rs.capture(r,h,k,v,'validation')
        records[k]['file']=records[k]['file'].as_posix()
        return rs.sample(rgb,xy,h['size'])
    if not np.array_equal(white,capture('Mixed',weights)):
        raise ValueError('Changed calibration field')
    dark=capture('Dark',weights*1.e-12)
    basis,stats=calibrate(transport,white,dark,weights)
    probes=dict(Quarter=weights*.25,Double=weights*2.,Softbox=np.full_like(weights,.07142857143))
    for k,axis in OPT['probes'].items():
        probes[k]=move(dirs,weights,axis)
    def check(k,v):
        actual=capture(k,v)
        return dict(raw=rs.diff(rs.compose(transport,v),actual),local=rs.diff(predict(basis,v,dark),actual))
    tests={k:check(k,v) for k,v in probes.items()}
    if not valid([tests[k]['local'] for k in OPT['probes']]):
        raise ValueError('Local illumination model failed')
    hint,a,rays=rs.sky.a.probes()
    if hint!=p:
        raise ValueError('Different light field')
    meta=dict(settings=OPT,header=digest(rs.PAGE/'summary.json'),calibration=stats,validation=tests,
          registers=records.copy(),specular=digest(a/'directions.npz'),worker=digest(__file__))
    root=r/'local'/signature(None,meta,[])[:14]
    guide=root/'request.json'
    if not guide.is_file():
        write(guide,meta)
    if read(guide)!=meta:
        raise ValueError('Lighting calibration collision')
    brdf=rs.sky.lobes(np.vstack(rays),dirs)
    table={}
    for k,params in OPT['profiles'].items():
        output=root/(k+'.json')
        if not output.exists():
            guess=fit(basis,dark,ref,train,brdf,weights,dirs,params)
            write(output,dict(source=digest(guide),**guess))
        output_row=read(output)
        if output_row['source']!=digest(guide):
            raise ValueError('Stale local fit')
        table[k]=output_row
        print('Within angular bounds',k,round(output_row['estimate'],5),round(output_row['peak'],5),flush=True)
    order=sorted(table,key=lambda k:table[k]['estimate'])
    stage=dict(root=root.relative_to(ROOT).as_posix(),settings=digest(guide),validation=tests,
             calibration=stats,fit=table,order=order,source=meta['header'],pathways=records.copy())
    write(PAGE/'estimate.json',stage)
    if not expose:
        return stage
    # True mixed-field prediction check and separate, newly seeded original-size photographs.
    tests={}
    lights={'control':None}
    for k in order[:OPT['examine']]:
        key='Local_'+k+'_'+root.name
        tests[k]=check(key,np.array(table[k]['weights']))
        if not valid([tests[name]['local'] for name in tests]+[stage['validation'][n]['local'] for n in OPT['probes']]):
            continue
        lights[k]=read(r/key/'request.json')['light']
    status=dict(input=digest(PAGE/'estimate.json'),checks=tests,records=records,registered=lights)
    write(PAGE/'accuracy.json',status)
    rows={}
    with on('CPU'):
        for k,light in lights.items():
            folder=turn.capture(root/'renders',k,'held',light,digest(PAGE/'accuracy.json'),OPT['held'])
            rows[k]=rs.il.inspect(folder,p)
    outcome=dict(input=digest(PAGE/'accuracy.json'),rows=rows,
            accepted=[k for k in rows if k!='control' and rs.il.better(rows['control']['observed'],rows[k]['observed'])])
    write(PAGE/'outcome.json',outcome)
    print('Held comparison',outcome['accepted'],flush=True)
    return outcome


if __name__=='__main__':
    study()
