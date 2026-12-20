"""Learn the lamp response from a rejected exposure and protect each frame shadow."""
import numpy as np
import cv2 as cv
from . import spectral_balance as sb
from .feedback import WORK,load_rgb
from .common import CP,ROOT,read,write,digest
from .transport import LUMA
from .irradiance import display
from .regions import blur


def operator(traces,size,scale):
    """Transpose bilinear sampling and Gaussian filtering onto contrast weights."""
    from .practicals import sections
    w,h=size
    combined=[]
    for line in traces:
        xy,_,u,_=sections([line],scale)
        a,b=abs(u)>.69,abs(u)<.23
        mass=(a/a.sum()-b/b.sum())/len(xy)
        q=np.round(xy*32.)/32.
        x,y=np.floor(q).astype('i').transpose(2,0,1)
        fx,fy=q[...,0]-x,q[...,1]-y
        weights=np.zeros((h,w),float)
        for i,c in enumerate((1.-fx,fx)):
            for j,d in enumerate((1.-fy,fy)):
                np.add.at(weights,((y+j).clip(0,h-1),(x+i).clip(0,w-1)),mass*c*d)
        combined.append(cv.GaussianBlur(weights,(0,0),2.*scale,borderType=cv.BORDER_REFLECT))
    return np.asarray(combined)


def correct(fixed,field,delta,observed,trust):
    """Damped Broyden update. Keep the full measured base and change only its derivative."""
    residual=observed-np.einsum('...ci,ic->...c',field,delta)
    norm=np.sum(delta**2,0)
    step=np.where(norm>1.e-12,delta/np.maximum(1.e-12,norm),0.)
    adjusted=field+residual[...,None]*(trust*step.T)
    return fixed+field.sum(-1)-adjusted.sum(-1),adjusted


def contrast(x,data,cam):
    power=sb.rebalance(x[:-1].reshape(-1,3))[0]
    flux=data['fixed']+np.einsum('nci,ic->nc',data['field'],power)
    rgb,slope=display(flux,cam['gamma']*np.exp(x[-1]),cam['exposure'])
    w=data['operator']
    value=w@(rgb@LUMA)
    through=slope*LUMA
    partial=np.einsum('bn,nc,nci->bic',w,through,data['field'],optimize=True)
    gamma=-w@((rgb*np.log(np.maximum(rgb,1.e-10)))@LUMA)
    dx=(partial*power)@sb.SPECTRA.T
    return value,np.column_stack([dx.reshape(len(w),-1),gamma])


def bounded(x,data,camera,required,penalty):
    bands,j=contrast(x,data,camera)
    error=np.minimum(bands-required,0.)
    return .5*penalty*(error@error),penalty*(error@j)


def eligible(start,trial,gap):
    return bool(np.all(np.array(trial['bands'])>=np.asarray(start['bands'])+gap)
         and trial['shadow']<start['shadow']*1.005
         and sb.select(start,[trial]) is not None)


OPT=read(ROOT/'configs/shadow-constraints.json')


def lamp_step(field,fixed,prior,active,size,opt):
    prior_demo=WORK/'p130_spectra'
    proof=prior_demo/'balance.json'
    if not (proof.is_file() and (prior_demo/'matched.png').is_file()):
        return fixed,field,dict(applied=False,reason='Missing prior measured perturbation')
    trial=read(proof)
    base=WORK/trial['parent']
    movement=np.asarray(trial['selected']['gain'])
    if (sb.identify(read(base/'params.json')['light']['calibrated']).shape!=prior.shape or
        read(base/'params.json')['light']['calibrated']!=
            sb.restore(prior,*[read(sb.EXPOSURES/'lights.json')[k] for k in ['original','blocks','emitters']])):
        return fixed,field,dict(applied=False,reason='Different starting light sources')
    delta=movement[active]/np.maximum(1.e-7,prior[active])-1.
    def flux(p):
        cam=read(p/'params.json')['camera']
        rgb=load_rgb(p/'matched.png',size)
        return sb.to_linear(rgb,cam['gamma'],cam['exposure'])
    observed=flux(prior_demo)-flux(base)
    expected=np.einsum('hwci,ic->hwc',field,delta.astype('f'))
    res=observed-expected
    blurred=blur(res,opt['sigma'])
    correction=np.clip(blurred,-opt['secant_limit'],opt['secant_limit'])
    a,h=correct(fixed,field,delta.astype('f'),expected+correction,opt['confidence'])
    corrected=np.einsum('hwci,ic->hwc',h,delta.astype('f'))
    return a,h,dict(applied=True,start=base.name,end=prior_demo.name,
        reference_sha=digest(prior_demo/'matched.png'),mae=[abs(res).mean(),abs(observed-corrected).mean()],
        response_change_p95=np.percentile(abs(correction),95))


def assemble(view,parent,opt=OPT):
    from .rim_light import OPT as rim
    from .spotlight import organize
    cv.setNumThreads(4)
    cfg=read(parent/'params.json')
    camera=cfg['camera']
    prior=sb.identify(cfg['light']['calibrated'])
    active=np.flatnonzero(prior.max(1)>0.)
    fixed,bank,_,record=sb.exposures(sb.EXPOSURES)
    size=fixed.shape[1::-1]
    field=np.ascontiguousarray(bank[:,:,:,active])
    del bank
    existing=load_rgb(parent/'matched.png',size)
    actual=sb.to_linear(existing,camera['gamma'],camera['exposure'])
    data,pack,fixed,field=sb.design(view,fixed,field,prior[active],actual,sb.OPT)
    fixed,field,receipt=lamp_step(field,fixed,prior,active,size,opt)
    pack.update(organize(data,fixed,field))
    check=data['check']
    region=dict(weight=data['visible'],hold=data['tile'],xy=data['arcs'][check],mask=data['strip'][check],
                u=data['u'],scale=data['px'],skin=data['skin'])
    scale=size[0]/view['rgb'].shape[1]
    indices=rim['band_indices']
    m=operator([view['ann']['cast_shadow_bands'][k] for k in indices],size,scale)
    keep=np.max(np.abs(m),axis=0)>1.e-12
    optics={'field':field[keep].astype(float),'fixed':fixed[keep].astype(float),'operator':m[:,keep]}
    start=sb.score(data['target'],existing,region)
    start['bands']=255.*np.einsum('bij,ij->b',m,existing@LUMA)
    return dict(pack=pack,camera=camera,region=region,receipt=receipt,active=active,prior=prior,observer=optics,
             fixed=fixed,field=field,bank=record,baseline=start,target=data['target'])


def solve(data,pressure,penalty,gap,opt=OPT):
    from scipy.optimize import minimize
    k=len(data['active'])
    start=np.zeros(3*k+1)
    limits=[sb.OPT['log_power'],sb.OPT['log_tint'],sb.OPT['log_tint']]*k+[sb.OPT['log_gamma']]
    need=(np.asarray(data['baseline']['bands'])+gap)/255.
    def objective(x):
        f,g=sb.fit_loss(x,data['pack'],data['camera'],pressure,penalty)
        u,v=bounded(x,data['observer'],data['camera'],need,opt['stiffness'])
        return f+u,g+v
    res=minimize(objective,start,jac=True,method='L-BFGS-B',
              bounds=[(-v,v) for v in limits],options=dict(maxiter=opt['iterations'],ftol=1.e-11,gtol=1.e-8,maxcor=17))
    if not np.isfinite(res.x).all() or not np.isfinite(res.fun):
        raise ValueError('Unstable contact-shadow solution')
    return res.x,dict(steps=res.nit,status=str(res.message),final=res.fun)


def estimate(data,x):
    gain=sb.rebalance(x[:-1].reshape(-1,3))[0]
    gamma=data['camera']['gamma']*np.exp(x[-1])
    radiance=data['fixed']+np.einsum('hwci,ic->hwc',data['field'],gain.astype('f'))
    image=sb.to_display(np.maximum(.0,radiance),gamma,data['camera']['exposure'])
    full=data['prior'].copy()
    full[data['active']]*=gain
    value=sb.score(data['target'],image,data['region'])
    return dict(gamma=gamma,gain=full,**value,bands=contrast(x,data['observer'],data['camera'])[0]*255.),image


def ranking(row):
    return sb.trade(row)-.0064*np.mean(row['bands'])


def simulate(parent,folder,view,opt=OPT):
    from .generate_textures import png
    folder.mkdir(exist_ok=True,parents=True)
    root=folder/'predictions'
    root.mkdir(exist_ok=True)
    data=assemble(view,parent,opt)
    region=data['region']
    np.savez_compressed(folder/'control.npz',**region)
    start=data['baseline']
    report=dict(parent=parent.name,image=digest(parent/'matched.png'),options=opt,reference=start,
          bank=digest(sb.EXPOSURES/'results.json'),active=data['active'],secant=data['receipt'])
    print('Base',start,'adjusted',data['receipt'],flush=True)
    results=[]
    for i,(pressure,penalty,gap) in enumerate(opt['sweep']):
        path=root/('%02d.json'%i)
        if path.is_file() and read(path)['inputs']==sb.readable(report):
            results+=read(path)['proposals']
            continue
        params,objective=solve(data,pressure,penalty,gap,opt)
        rows=[]
        for j,t in enumerate(opt['blends']):
            name='%02d_%02d'%(i,j)
            row,frame=estimate(data,t*params)
            row.update(name=name,mix=t,gap=gap,pressure=pressure,regularization=penalty)
            print('Protection',name,eligible(start,row,opt['threshold']),
                np.round([row[k] for k in ['lab','absolute','broad','shadow','clip']]+list(row['bands']),5),flush=True)
            rows.append(row)
            png(root/(name+'.png'),frame)
        write(path,dict(inputs=report,solution=objective,proposals=rows))
        results+=rows
    chosen=min((r for r in results if eligible(start,r,opt['threshold'])),key=ranking,default=None)
    bank=data['bank']
    lamps=(sb.restore(np.array(chosen['gain']),bank['original'],bank['blocks'],bank['emitters'])
              if chosen else None)
    report.update(selected=chosen,lamps=lamps)
    write(folder/'balance.json',report)
    return report


def verified(diagnostics,threshold):
    from .rim_light import OPT as rim
    goal,before,after=np.array(diagnostics['contrasts'])[:,rim['band_indices']]
    improvement=abs(before-goal)-abs(after-goal)
    ok=sb.approved(diagnostics['baseline'],diagnostics['measured'],diagnostics,diagnostics['band_error'])
    return bool(ok and np.min(improvement)>=threshold and
                diagnostics['measured']['shadow']<=diagnostics['baseline']['shadow']*1.005)


def proposal(parent,folder,cfg,view):
    """Recalibrate spectral derivatives using the previous measured response. Protect the signed contrast of both principal rim shadows, independently of held skin colour and eye support."""
    from .rim_light import apply
    path=folder/'balance.json'
    report=read(path) if path.is_file() else simulate(parent,folder,view)
    if (report['image']!=digest(parent/'matched.png') or report['bank']!=digest(sb.EXPOSURES/'results.json')
       or report['options']!=OPT):
        raise ValueError('Remeasure the lamp response')
    if report['selected'] is None:
        raise sb.NoSetting('No improvement while preserving both cast contrasts')
    apply(cfg,report)
    cfg['quality']=OPT['proposal_samples']
    return dict(reference=report['reference'],prediction=report['selected']['name'],record=digest(path),
          gamma=cfg['camera']['gamma'],correction=report['secant'],bound=OPT['actual_change_min'])


def criterion(parent,folder,before,after):
    _,stats=sb.criterion(parent,folder,before,after)
    return verified(stats,OPT['actual_change_min']),stats


if __name__=='__main__':
    import sys
    from .surface_pass import search
    skip='' if (sb.EXPOSURES/'results.json').exists() else 'Unavailable lamp measurements'
    search(sys.modules[__name__],'ocular_lighting','shadow_constraints','p136_guard',
         'front bare_face eye right45 skin',skip,errors=(sb.NoSetting,))
