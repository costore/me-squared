"""Calibrate paired changes to a swept, refracted pad arm using actual Cycles radiance."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from . import pad_fittings as fit
WORK=CP/'feedback'
OPT=read(ROOT/'configs/return-wire.json')


def field(p,n,opt=OPT):
    """Map camera-plane handle offsets to individual metal rings, preserving each section."""
    q=np.asarray(p,dtype='d')
    if (q.shape!=(3,2) or not np.isfinite(q).all() or np.any(np.linalg.norm(q,axis=1)>opt['max_applied_mm'])
          or n<92):
        raise ValueError('Out-of-range return arm control')
    t=np.linspace(0.,1.,n)
    a,b,c=[fit.smoothstep(t,lo,hi) for lo,hi in [(.13,.38),(.38,.67),(.67,.94)]]
    arm=np.column_stack([a*(1.-b),b*(1.-c),c])@q
    socket=np.array([.0,.16,.34,.79,.97,1.,1.])[:,None]*q[-1]
    return {'Pad screw':np.tile(q[-1],(336,1)),'Pad socket':socket.repeat(56,axis=0),
                'Pad arm':arm.repeat(20,axis=0)}


def steps(opt=OPT):
    from scipy.linalg import hadamard
    return hadamard(8)[:,1:7]*opt['step_mm']


def estimate(ctx,center,shots,opt=OPT):
    import cv2 as cv
    h=steps(opt)
    if shots.shape!=(len(h),*center.shape) or not np.isfinite(shots).all():
        raise ValueError('Incomplete optical calibration')
    j=np.tensordot(h.T,shots-center,axes=1)/(len(h)*opt['step_mm']**2)
    # No validation intensity is allowed into the normal equations, even via the coarse bands.
    enabled=~ctx['held']
    residual=np.where(enabled,ctx['gray']-center,0.)
    response=np.concatenate([residual[:,:,None],j.transpose(1,2,0)],2)*enabled[:,:,None]
    result=[]
    for side in ctx['sides']:
        lhs=np.zeros((6,6))
        rhs=np.zeros(6)
        mask=side['combined']*enabled
        for scale in opt['smoothing_px']:
            sigma=ctx['unit']*scale
            if not sigma:
                obs=response
            else:
                obs=cv.GaussianBlur(response,(0,0),sigma)
                obs=obs/np.maximum(.16,cv.GaussianBlur(enabled.astype('d'),(0,0),sigma))[:,:,None]
            r=obs[:,:,0].ravel()
            design=obs[:,:,1:].reshape(-1,6)
            weight=mask.ravel()/np.maximum(abs(r),opt['irls_floor'])
            lhs+=design.T@(weight[:,None]*design)
            rhs+=design.T@(weight*r)
        ridge=opt['ridge']*np.trace(lhs)/6.
        if ridge<1.e-9:
            raise fit.Unsupported('No measurable arm response on one of the camera sides')
        result.append(np.linalg.solve(lhs+np.eye(6)*ridge,rhs))
    return np.array(result).reshape(2,3,2)


def select(rows,valid):
    if not valid or not valid[0] or len(valid)!=len(rows):
        raise ValueError('Invalid reference arm mounting')
    ids=[i for i,ok in enumerate(valid) if ok]
    return ids[fit.choose([rows[j] for j in ids])]


def clamp(ctrl,opt=OPT):
    return ctrl/np.maximum(1.,np.linalg.norm(ctrl,axis=2,keepdims=True)/opt['limit_mm'])


def expose(src,lab,view,trials,samples,seed,cpu=False):
    from .waterline import border
    from .production_batches import on
    from .runtime import blender
    from .optical_series import check
    from .exposure_cache import retain_cpu
    rect=fit.box(view)
    wh=list(view['rgb'].shape[1::-1])
    spec=dict(model=digest(src/'portrait.blend'),trials=trials,resolution=wh,samples=samples,
               seed=seed,box=rect,border=border(rect,wh),code=digest(ROOT/'scripts/probe_return_wire.py'))
    doc=lab/'plan.json'
    if not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Different arm calibration')
    report=lab/'series.json'
    if not report.is_file():
        blender('Arm camera response','probe_return_wire','study',lab,file=src/'portrait.blend',
                   log=lab/'cycles.log')
    rows=read(report)
    if check(lab,rows):
        for row,t in zip(rows,trials,strict=True):
            if row['geometry']['settings']!=t['params']:
                raise ValueError('Different pad arm coordinates')
        return lab
    if cpu:
        raise ValueError('Unpaired arm exposures')
    retain_cpu(lab)
    with on('CPU'):
        return expose(src,lab/'cpu',view,trials,samples,seed,True)


def trial(i,ctrl):
    return {'params':[i,np.asarray(ctrl).tolist()]}


def calibrate(src,lab,view,opt=OPT):
    from .saddle import target
    from .feedback import load_rgb
    from .transport import LUMA
    if not target(view) or not (src/'optics.npz').is_file():
        raise fit.Unsupported('No reference wire')
    probes=[trial(opt['base'],np.zeros((2,3,2)))]
    probes+=[trial(opt['base'],np.tile(h.reshape(1,3,2),(2,1,1))) for h in steps(opt)]
    cal=expose(src,lab/'calibration',view,probes,opt['samples'],opt['seed'])
    if not all(r['geometry']['valid'] for r in read(cal/'series.json')):
        raise fit.Unsupported('Unsafe wire response probe')
    ctx=fit.context(view)
    x,y,r,t=ctx['box']
    frames=np.array([load_rgb(cal/f'{i:03d}.png')[y:t,x:r]@LUMA for i in range(len(probes))])
    delta=estimate(ctx,frames[0],frames[1:],opt)
    report=dict(controls=delta.tolist(),proof=digest(cal/'series.json'))
    write(lab/'slope.json',report)
    print('Arm offset mm',delta,flush=True)
    return report


def study(src,lab,view,opt=OPT):
    stats=calibrate(src,lab,view,opt)
    delta=np.asarray(stats['controls'])
    trials=[trial(0,np.zeros_like(delta))]+[trial(idx,clamp(delta*gain,opt)) for idx,gain in opt['test']]
    samples=expose(src,lab/'search',view,trials,opt['samples'],opt['seed']+1)
    ctx=fit.context(view)
    values=fit.ratings(samples,ctx)
    rows=[r['geometry'] for r in read(samples/'series.json')]
    valid=[r['valid'] for r in rows]
    best=select(values,valid)
    result=dict(selected=best,trial=trials[best],valid=valid,initial=values,calibration=stats,
          first=digest(samples/'series.json'),verified=False,sides=rows[best]['sides'])
    if best:
        final=expose(src,lab/'check',view,[trials[0],trials[best]],opt['confirmation'],opt['seed']+2)
        checks=fit.ratings(final,ctx)
        verified=[r['geometry'] for r in read(final/'series.json')]
        if (verified[0]!=rows[0] or verified[1]!=rows[best]):
            raise ValueError('Unrepeatable arm configuration')
        result.update(confirmation=checks,second=digest(final/'series.json'),verified=fit.choose(checks)==1)
    write(lab/'solution.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Estimate camera-plane tangents of both refracted arm curves by eight orthogonal physical perturbations. Keep welds, lens clearance and nose-pad contacts. Test again under a different seed."""
    lab=folder/'fit'/parent.name
    result=study(parent,lab,view)
    if not result['verified']:
        raise fit.Unsupported('No safe wire geometry passed both optical checks')
    t=result['trial']
    cfg['native']=dict(return_wire=dict(trial=t,sides=result['sides']))
    return dict(settings=dict(zip(fit.OPT['parameters'],fit.OPT['trials'][t['params'][0]],strict=True)),
          lateral_mm=t['params'][1],contacts=result['sides'],confirmation=digest(lab/'solution.json'),
          note='Small monocular image-space corrections to the 3D curves. Hidden hinges are inferred.')


def main():
    from .native_pass import perform
    return perform('pad_fittings','return_wire','p194_wire',proposal,fit.criterion,
                'front face eye bare_face left45 right45 left90 right90',fit.Unsupported)


if __name__=='__main__':
    main()
