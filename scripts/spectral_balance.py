"""Re-fit colour and bounce energy after introducing narrow frame shadows.

The reference view drives physical emitter colours, powers and the camera
transfer only. No measured shadow, reflectance or screen gradient is written
into the material. Tests are on reserved image blocks and actual renders.
"""
import numpy as np
import cv2 as cv
from .common import CP,ROOT,digest,write,read
from .feedback import WORK,load_rgb
from .irradiance import display,pseudo_huber,profiles,rebase
from .practicals import to_linear,to_display
from .spotlight import prepare,organize,exposures,control_score,restore
from .transport import LUMA

OPT=read(ROOT/'configs/spectral-balance.json')
EXPOSURES=CP/'31_rim_incidence/emission'
# D65 chromaticity, unit white. Work in CIELAB / 100 to keep the solver well-scaled.
XYZ=np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],
              [.0193339,.1191920,.9503041]])
XYZ/=XYZ.sum(1,keepdims=True)
OPPONENT=np.array([[.0,1.16,0.],[5.,-5.,0.],[0.,2.,-2.]])
SPECTRA=np.array([[1.,1.,1.],[1.,-.34,0.],[0.,-.18,1.]])


def colour(rgb):
    a=(rgb+.055)/1.055
    main=rgb>.04045
    xyz=np.where(main,a**2.4,rgb/12.92)@XYZ.T
    delta=6./29.
    root=np.cbrt(np.maximum(xyz,delta**3))
    f=np.where(xyz>delta**3,root,xyz/(3.*delta**2)+4./29.)
    value=f@OPPONENT.T
    value[:,0]-=.16
    def adjoint(g):
        irr=((g@OPPONENT)/(3.*root**2))@XYZ
        return irr*np.where(main,(2.4/1.055)*a**1.4,1./12.92)
    return value,adjoint


def rebalance(x):
    gain=np.exp(x@SPECTRA)
    return gain,lambda g:(gain*g)@SPECTRA.T


def distance(d,weight,cap):
    """Vector Charbonnier penalty keeps the hue direction of large residuals."""
    scale=np.sqrt(cap*cap+np.einsum('ij,ij->i',d,d))
    return np.dot(weight,(scale-cap)*cap),d*(weight*cap/scale)[:,None]


def patch_cost(d,weight,ids,cap):
    mass=np.bincount(ids,weight)
    factor=weight/(1.e-16+mass[ids])
    avg=np.stack([np.bincount(ids,factor*c) for c in d.T],1)
    value,grad=distance(avg,mass,cap)
    return value,grad[ids]*factor[:,None]


def fit_loss(parameters,data,camera,shadow,prior):
    """Photometric derivative through lamp transport, camera and D65 observer."""
    x=parameters[:-1].reshape(-1,3)
    gain,pull=rebalance(x)
    gamma=camera['gamma']*np.exp(parameters[-1])
    radiance=data['fixed']+np.einsum('nci,ic->nc',data['field'],gain)
    rgb,jac=display(radiance,gamma,camera['exposure'])
    w=data['points']
    n=len(w)
    lab,adjoint=colour(rgb[:n])
    residual=lab-data['lab']
    a,da=distance(residual,w,.026)
    b,db=patch_cost(residual,w,data['tile'],.027)
    c,dc=patch_cost(residual,w,data['district'],.013)
    rgb_err,drgb=pseudo_huber(rgb[:n]-data['reference'][:n],w[:,None]/3.,.042)
    grad=np.zeros_like(rgb)
    grad[:n]=adjoint(da+.56*db+.238*dc)+.54*drgb
    cost=a+.56*b+.238*c+.54*rgb_err
    mask=data['arc_weight']
    actual=(rgb[n:]@LUMA).reshape(mask.shape)
    goal=(data['reference'][n:]@LUMA).reshape(mask.shape)
    signed,d_signed=profiles(actual-goal,mask,data['u'])
    log,d_log=profiles(np.log((actual+.088)/(goal+.088)),mask,data['u'])
    cost+=shadow*(.74*signed+.226*log)
    grad[n:]=shadow*(.74*d_signed+.226*d_log/(actual+.088)).reshape(-1,1)*LUMA
    dg=-np.sum(grad*rgb*np.log(np.maximum(rgb,1.e-10)))
    optical=jac*grad
    exposure=2.**camera['exposure']
    overflow=np.maximum(0.,radiance[:n]*exposure-.931)
    cost+=.072*np.sum(w[:,None]*overflow**2)
    optical[:n]+=.144*exposure*w[:,None]*overflow
    m=np.einsum('nci,nc->ic',data['field'],optical)
    regular=np.array([1.,3.43,3.43])*prior
    cost+=np.sum(regular*x**2)+.00094*parameters[-1]**2
    return cost,np.r_[(pull(m)+2.*regular*x).ravel(),dg+.00188*parameters[-1]]


def single_score(target,frame,weight):
    use=weight>.001
    a,b=[colour(img[use].astype('d'))[0] for img in (target,frame)]
    delta=(a-b)*100.
    prob=weight[use].astype('d')
    if not len(prob):
        raise ValueError('No independent skin samples')
    return dict(lab=np.average(np.linalg.norm(delta,axis=1),weights=prob),
          tone=np.average(abs(delta[:,0]),weights=prob)*.01,
          colour=np.average(np.linalg.norm(delta[:,1:],axis=1),weights=prob)*.01)


def trade(r):
    return r['lab']+33.*r['absolute']+13.*r['broad']+21.*r['colour']+3.75*r['shadow']+4.*r['clip']


def select(start,rows,opt=OPT):
    allowed=[r for r in rows if r['shadow']<=start['shadow']*opt['max_relative_shadow']
            and r['clip']<=start['clip']+opt['clip_allowance']
            and r['lab']<=start['lab']*(1.-opt['min_skin_change'])
            and r['absolute']<=1.008*start['absolute'] and trade(r)<trade(start)]
    return min(allowed,key=trade,default=None)


def fit(data,camera,pressure,prior,opt=OPT):
    from scipy.optimize import minimize
    k=data['field'].shape[2]
    parameters=np.zeros(3*k+1)
    bounds=[opt['log_power'],opt['log_tint'],opt['log_tint']]*k+[opt['log_gamma']]
    sol=minimize(fit_loss,parameters,args=(data,camera,pressure,prior),jac=True,method='L-BFGS-B',
                 bounds=[(-b,b) for b in bounds],
                 options=dict(ftol=2.e-11,gtol=3.e-8,maxiter=opt['max_iterations'],maxcor=23))
    if not np.isfinite(sol.x).all() or not np.isfinite(sol.fun):
        raise ValueError('Diverged light fit')
    return sol.x,dict(steps=sol.nit,objective=sol.fun,status=str(sol.message))


def design(view,fixed,field,prior,actual,opt):
    from .evaluate import sample_regions
    data=prepare(view,fixed,opt)
    # work only on active columns. Column units are now the power of the last
    # accepted rig instead of a unit lamp shared across the whole experiment.
    fixed,differential=rebase(fixed,field,prior.astype('f'),actual)
    differential*=prior.astype('f').T[None,None]
    h,w=fixed.shape[:2]
    skin=cv.resize(sample_regions(view)['skin'].astype('f'),(w,h),interpolation=cv.INTER_AREA)
    y,x=np.unravel_index(data['sites'],(h,w))
    if np.any(data['tile'][y,x]):
        raise ValueError('Reserved colour targets in training set')
    data['skin']=skin*data['tile']
    v=data['weights']*(.49+1.18*skin[y,x])
    data['weights']=v/v.sum()
    pack=organize(data,fixed,differential)
    pack['lab']=colour(pack['reference'][:len(v)])[0]
    for name,width in [('tile',opt['tile_px']),('district',opt['district_px'])]:
        span=max(1,round(data['px']*width))
        pack[name]=y//span*(1+w//span)+x//span
    return data,pack,fixed,differential


def score(target,frame,region):
    (weight,hold,xy,mask,u,px,skin)=(region[key] for key in ('weight','hold','xy','mask','u','scale','skin'))
    photometric=control_score(target,frame,weight,hold,xy,mask,u,float(px))
    return dict(**photometric,**single_score(target,frame,skin))


def identify(lamps):
    # A rejected rim search can leave the rig at the original bank.
    bank=read(EXPOSURES/'lights.json')
    if bank['original']==lamps:
        prior=np.zeros((len(bank['blocks'])+len(bank['emitters']),3))
        prior[:len(bank['blocks'])]=1.
        return prior
    for path in [WORK/'p123_key/directions.json', *sorted(WORK.glob('p*/balance.json'),reverse=True)]:
        if path.is_file():
            prev=read(path)
            if lamps==prev.get('lamps'):
                prior=np.array(prev['selected']['gain'])
                if restore(prior,bank['original'],bank['blocks'],bank['emitters'])==lamps:
                    return prior
    raise ValueError('Unrecognised lamp layout. Repeat the transport capture.')


def simulate(parent,folder,view,opt=OPT):
    from .generate_textures import png
    cv.setNumThreads(5)
    cfg=read(parent/'params.json')
    camera=cfg['camera']
    prior=identify(cfg['light']['calibrated'])
    active=np.flatnonzero(prior.max(1)>0.)
    fixed,field,_,bank=exposures(EXPOSURES)
    size=fixed.shape[1::-1]
    existing=load_rgb(parent/'matched.png',size)
    actual=to_linear(existing,camera['gamma'],camera['exposure'])
    data,pack,fixed,field=design(view,fixed,np.ascontiguousarray(field[:,:, :,active]),prior[active],actual,opt)
    check=data['check']
    region=dict(weight=data['visible'],hold=data['tile'],xy=data['arcs'][check],mask=data['strip'][check],
                u=data['u'],scale=data['px'],skin=data['skin'])
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'control.npz',**region)
    report=dict(parent=parent.name,image=digest(parent/'matched.png'),options=opt,
        bank=digest(EXPOSURES/'results.json'),reference=score(data['target'],existing,region),
        active=active,skin_pixels=int((data['skin']>.5).sum()),training=len(data['sites']))
    print('Original',report['reference'],flush=True)
    rows=[]
    root=folder/'predictions'
    root.mkdir(exist_ok=True)
    for i,(pressure,prior_weight) in enumerate(opt['sweep']):
        path=root/('%02d.json'%i)
        if path.exists() and read(path)['inputs']==readable(report):
            rows.extend(read(path)['proposals'])
            continue
        x,log=fit(pack,camera,pressure,prior_weight,opt)
        current=[]
        for j,t in enumerate(opt['blend']):
            multiplier=rebalance(x[:-1].reshape(-1,3)*t)[0]
            gamma=camera['gamma']*np.exp(t*x[-1])
            radiance=fixed+np.einsum('hwci,ic->hwc',field,multiplier.astype('f'))
            estimate=to_display(np.maximum(.0,radiance),gamma,camera['exposure'])
            result=score(data['target'],estimate,region)
            gain=prior.copy()
            gain[active]*=multiplier
            key='%02d_%02d'%(i,j)
            current.append(dict(name=key,pressure=pressure,prior=prior_weight,mix=t,
                       gamma=gamma,gain=gain,**result))
            png(root/(key+'.png'),estimate)
        print('Step',i, np.round([[r[k] for k in ('lab','colour','absolute','shadow','clip','gamma')]
                for r in current],5).tolist(),flush=True)
        rows+=current
        write(path,dict(inputs=report,solution=log,proposals=current))
    chosen=select(report['reference'],rows,opt)
    lamps=restore(np.array(chosen['gain']),bank['original'],bank['blocks'],bank['emitters']) if chosen else None
    report.update(selected=chosen,lamps=lamps)
    write(folder/'balance.json',report)
    return report


def readable(value):
    import json
    return json.loads(json.dumps(value,default=lambda x:x.tolist()))


def approved(start,after,features,contrast,opt=OPT):
    base,skin=features['delta_e'][:,0]
    return bool(select(start,[after],opt) is not None and contrast[1]<=contrast[0]*opt['max_band_loss']
         and skin<base*(1.-opt['min_skin_change']) and features['aligned'][1]>=features['aligned'][0]-.007
         and features['dino'][1]<=features['dino'][0]*1.014)


class NoSetting(ValueError):
    pass


def proposal(parent,folder,cfg,view):
    """Use the latest measured Cycles residual to rebalance existing light spectra and gamma. Require better colour at three spatial scales, protect cast contrast and test a full independent rerender."""
    from .rim_light import apply
    path=folder/'balance.json'
    report=read(path) if path.exists() and (folder/'control.npz').exists() else simulate(parent,folder,view)
    if report['options']!=OPT or report['bank']!=digest(EXPOSURES/'results.json') or report['image']!=digest(parent/'matched.png'):
        raise ValueError('Reload the new measurement before rebalancing')
    if not report['selected']:
        raise NoSetting('No eligible directional fit on held-out skin and shadow samples')
    apply(cfg,report)
    cfg['quality']=OPT['samples']
    return dict(shading=digest(path),prediction=report['selected']['name'],reference=report['reference'],
                gamma=cfg['camera']['gamma'],rig='Original emitter positions, powers and spectra adjusted')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .rim_section import score_shadow
    from .rim_light import OPT as settings
    view=selected()[0]
    with np.load(folder/'control.npz') as f:
        region=dict(f)
    size=region['weight'].shape[::-1]
    target=cv.resize(view['rgb'].astype('f')/255.,size,interpolation=cv.INTER_AREA)
    a,b=[score(target,load_rgb(p/'matched.png',size),region) for p in (parent,folder)]
    goal,old,new=score_shadow(view,parent,folder)
    band=settings['band_indices']
    contrast=[np.mean(abs(v[band]-goal[band])) for v in (old,new)]
    diag=consistency(parent,folder,before,after,['skin','eyes','nose','periocular','glasses','lips'])
    return approved(a,b,diag,contrast),dict(baseline=a,measured=b,band_error=contrast,
          contrasts=[goal,old,new],objective=[trade(a),trade(b)],**diag)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    reason='' if (EXPOSURES/'results.json').exists() else 'No reference lamp transport'
    search(sys.modules[__name__],'tangent_field','balance','p130_spectra',
              'front bare_face eye left45 skin',reason,errors=(NoSetting,))
