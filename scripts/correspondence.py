"""Check a local RAFT model on known shifts, then measure only bidirectionally stable motion."""
import numpy as np
import cv2 as cv
from .common import CP,ROOT,MODELS,read,write,digest
from .regions import blur,smooth
from .raster import sample
from .feedback import load_rgb


def active_rect(center,multipliers,radius,size):
    if min(size)<128:
        raise ValueError('Face too small to test dense motion')
    dims=np.minimum(np.maximum(128,np.ceil(2.*np.array(multipliers)*radius/8.)*8.),np.array(size)//8*8)
    start=np.clip(np.rint(center-dims*.5),0.,np.array(size)-dims)
    return np.r_[start,dims].astype(int).tolist()


def lift(data,size):
    h,w=data.shape[:2]
    return cv.resize(data,tuple(size),interpolation=cv.INTER_LINEAR)*(np.array(size,'f')/[w,h]).astype('f')


def reciprocal(forward,reverse):
    h,w=forward.shape[:2]
    p=np.stack(np.meshgrid(np.arange(w),np.arange(h)),2).astype('f')+forward
    v=(p[:,:,0]>=0.)&(p[:,:,0]<=w-1.)&(p[:,:,1]>=0.)&(p[:,:,1]<=h-1.)
    return np.linalg.norm(sample(reverse,p)+forward,axis=2),v


def consensus(fields,confidence,radius,limit):
    """Robust local centre with visibility, outlier support and forward/backward weights."""
    power=confidence
    def weighted(w):
        return (w[:,:,:,None]*fields).sum(0)/np.maximum(.00001,w.sum(0)[:,:,None])
    displacement=weighted(power)
    for _ in range(6):
        error2=np.sum((fields-displacement)**2,-1)
        power=confidence/(1.+error2/(radius*radius))
        displacement=weighted(power)
    valid=power.mean(0)*smooth((limit-np.linalg.norm(displacement,axis=2))/(.34*limit))
    return displacement,valid


def compatible(record,px):
    return bool(record['median']<.45*px and record['p90']<1.2*px
                and record['zero']<.31*px and record['coverage']>.71)


def inference(work,folder,prefer):
    from .runtime import execute,graphics_slot
    from contextlib import nullcontext
    import os,sys
    py=os.getenv('PORTRAIT_TORCH_PYTHON','/usr/bin/python3')
    attempts=[(py,prefer),(py,'CPU'),(sys.executable,'CPU')]
    errors=[]
    for i,(interpreter,device) in enumerate(dict.fromkeys(attempts)):
        try:
            with (graphics_slot() if device=='HIP' else nullcontext()):
                execute([interpreter,'-m','scripts.flow_worker',work,device],
                  folder/f'flow_{i}.log','Optical flow '+device,stall_seconds=162)
            return read(work/'inference.json')
        except (RuntimeError,OSError) as exc:
            errors.append(str(exc))
    raise RuntimeError('Failed to run local motion analysis: '+' | '.join(errors))


def normalize(x,alpha,px):
    if alpha<=.0:
        return x
    luminance=x@np.array([.26,.63,.11],'f')
    shade=blur(luminance,13.7*px)
    delta=luminance-shade
    scale=np.sqrt(blur(delta**2,16.3*px)+.0025)
    adjusted=.5+.43*np.tanh(delta/(1.47*scale))
    return (1.-alpha)*x+alpha*adjusted[:,:,None]


def perturb(img,px):
    """Known small, non-affine deformation on the photograph with stationary borders."""
    h,w=img.shape[:2]
    y,x=np.mgrid[:h,:w].astype('f')
    t=(x+.5-w*.5)/w
    falloff=np.exp(-((y+.5-h*.5)/(.144*h))**2-(t/.299)**4)
    shift=px*np.stack([1.35*np.tanh(t*9.1),np.full_like(t,2.37)],2)*falloff[:,:,None]
    pos=np.stack([x,y],2)
    warped=sample(img,pos-shift,cv.INTER_CUBIC)
    step=shift.copy()
    for _ in range(4):
        step=sample(shift,pos+step)
    return warped,step


def sensitive(expected,actual,px):
    useful=np.linalg.norm(expected,axis=-1)>px*1.25
    err=np.linalg.norm(actual-expected,axis=-1)[useful]
    ratio=np.sum(actual[useful]*expected[useful])/max(.01,np.sum(expected[useful]**2))
    passed=bool(np.median(err)<.735*px and .62<ratio<1.38)
    return dict(accepted=passed,error_median=np.median(err),error_p90=np.percentile(err,90.),
                fraction=float(ratio),samples=len(err))


def prepare(work,source,render,view,opt):
    size=source.shape[1::-1]
    px=view['row']['face_width_px']/710.
    cases={}
    def register(key,a,b):
        path=work/(key+'.input.npy')
        np.save(path,np.stack([a,b]).astype('f'))
    for zone,ids in opt['patches'].items():
        center=np.mean(view['pts'][ids,:2],0)
        x,y,w,h=active_rect(center,opt['sizes'][zone],158.*px,size)
        cases[zone]=[x,y,w,h]
        a,b=[im[y:y+h,x:x+w] for im in [render,source]]
        if zone=='lips':
            step=np.float32(opt['test_shift'])*px
            T=np.eye(2,3,dtype='f')
            T[:,2]=step
            shifted=cv.warpAffine(b,T,(w,h),flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
            register('translation',b,shifted)
            register('identity',b,b)
            deformed,known=perturb(b,px)
            np.save(work/'local.npy',known)
            register('self_local',b,deformed)
            register('pair_local',a,deformed)
            register('pair_native',a,b)
        for k,(zoom,alpha) in enumerate(opt['variants']):
            dims=tuple(max(128,round(n*zoom/8.)*8) for n in (w,h))
            mode=cv.INTER_AREA if zoom<1. else cv.INTER_CUBIC
            register(zone+str(k),*(cv.resize(normalize(p,alpha,px),dims,interpolation=mode).clip(0.,1.)
                                     for p in [a,b]))
    order=['translation','identity','self_local','pair_native','pair_local']+[zone+str(k) for zone in cases for k in range(len(opt['variants']))]
    write(work/'request.json',dict(options=opt,cases=order))
    return cases,px


def calibrate(work,opt,px):
    delta=np.load(work/'translation.flow.npy')
    h,w=delta.shape[1:3]
    rim=int(.13*min(w,h))
    q=np.s_[:,rim:-rim,rim:-rim]
    err=delta[q]-np.array([1.,-1.])[:,None,None,None]*np.asarray(opt['test_shift'])*px
    mag=np.linalg.norm(err,axis=3)
    zero=np.linalg.norm(np.load(work/'identity.flow.npy')[q],axis=3)
    check=reciprocal(delta[0],delta[1])[0][q[1:]]
    known=np.load(work/'local.npy')
    self_check=sensitive(known,np.load(work/'self_local.flow.npy')[0],px)
    baseline=np.load(work/'pair_native.flow.npy')[0]
    actual=np.load(work/'pair_local.flow.npy')[0]-baseline
    y,x=np.mgrid[:h,:w].astype('f')
    paired=sensitive(sample(known,np.dstack([x,y])+baseline),actual,px)
    return dict(self_local=self_check,paired=paired,median=np.median(mag),p90=np.percentile(mag,90),zero=np.median(zero),
                coverage=np.mean(check<px),test_shift=np.asarray(opt['test_shift'])*px)


def options(variant):
    opt=read(ROOT/'configs/correspondence.json')
    override=opt.pop('large')
    if variant not in ('small','large'):
        raise ValueError('No approved checkpoint')
    return opt if variant=='small' else {**opt,**override}


def report(parent,folder,prefer='HIP',variant='small'):
    import tempfile
    from .analyze_photos import selected
    from .bootstrap import fetch
    from .generate_textures import png
    cv.setNumThreads(6)
    opt=options(variant)
    folder.mkdir(exist_ok=True,parents=True)
    path=MODELS/'raft'/opt['url'].split('/')[-1]
    path.parent.mkdir(exist_ok=True)
    fetch(path,opt['sha256'],opt['url'])
    view=selected()[0]
    src=view['rgb'].astype('f')/255.
    current=load_rgb(parent/'matched.png',src.shape[1::-1])
    with tempfile.TemporaryDirectory(dir=folder,prefix='motion_') as temp:
        from pathlib import Path
        work=Path(temp)
        cases,px=prepare(work,src,current,view,opt)
        model=inference(work,folder,prefer)
        check=calibrate(work,opt,px)
        check_pass=compatible(check,px) and check['paired']['accepted'] and check['self_local']['accepted']
        regions={}
        total=np.zeros_like(src)
        for zone,(x,y,w,h) in cases.items():
            flow=[]
            reliability=[]
            for i in range(len(opt['variants'])):
                pair=np.load(work/(zone+str(i)+'.flow.npy'))
                forward,backward=[lift(p,(w,h)) for p in pair]
                error,visible=reciprocal(forward,backward)
                reliability.append(visible/(1.+(error/(px*opt['consistency_px']))**2))
                flow.append(forward)
            field,confidence=consensus(np.stack(flow),np.stack(reliability),px*opt['robust_px'],px*opt['limit_px'])
            u,v=np.mgrid[0:h,0:w]
            distance=np.minimum(np.minimum(u,h-1-u),np.minimum(v,w-1-v))
            confidence*=smooth(distance/(.16*min(h,w)))
            np.savez(folder/(zone+'.npz'),flow=field,confidence=confidence,origin=np.array([x,y]))
            z=total[y:y+h,x:x+w]
            use=confidence>z[:,:,2]
            z[use]=np.c_[(.5+field[use]/(15.*px)).clip(0.,1.),confidence[use]]
            ok=confidence>.51
            regions[zone]=dict(frame=cases[zone],fraction=ok.mean(),
                displacement_px=np.percentile(np.linalg.norm(field[ok],axis=1),[25,50,90]) if ok.any() else None)
    png(folder/'motion.png',total)
    result=dict(model=model,parent=parent.name,reference=digest(parent/'matched.png'),
                compatible=check_pass,control=check,regions=regions,
                method='Positive X right and positive Y down on the photo. Four scale or local contrast settings. Blue is confidence.')
    if not check_pass:
        result.update(fallback='Do not drive geometry from the network',reason='Failed local translation validation')
    write(folder/'validation.json',result)
    return result


if __name__=='__main__':
    import sys
    from .feedback import WORK
    name=sys.argv[3] if len(sys.argv)>3 else 'small'
    report(WORK/sys.argv[1],CP/'20_correspondence'/sys.argv[1]/name,
           sys.argv[2] if len(sys.argv)>2 else 'HIP',name)
