"""Calibrate transfer of fine achromatic shading out of the albedo into integrable relief."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
import cv2 as cv
from .common import ROOT,CP,CONFIG,read,write,digest
from .regions import smooth,linear,srgb,blur
from .raster import sample
from .feedback import load_rgb
from .transport import LUMA

OPT=read(ROOT/'configs/tangent-field.json')


def jacobian(position,screen,valid):
    """Screen-space displacement in px/mm along unit surface U and orthonormal V."""
    p=position
    length=lambda x:np.linalg.norm(x,axis=-1)
    du=p[1:-1,2:]-p[1:-1,:-2]
    dv=p[:-2,1:-1]-p[2:,1:-1]
    u=screen[1:-1,2:]-screen[1:-1,:-2]
    v=screen[:-2,1:-1]-screen[2:,1:-1]
    a=length(du)
    b=np.sum(dv*du,axis=-1)/np.maximum(.00001,a)
    c=length(dv-b[:,:,None]*du/np.maximum(.00001,a[:,:,None]))
    first=u/np.maximum(.00001,a[:,:,None])
    other=(v-b[:,:,None]*first)/np.maximum(.00001,c[:,:,None])
    active=valid[1:-1,1:-1]&valid[:-2,1:-1]&valid[2:,1:-1]&valid[1:-1,:-2]&valid[1:-1,2:]
    active&=(a>.034)&(c>.034)&(a<.57)&(length(dv)<.57)
    active&=(np.maximum(length(first),length(other))<15.)
    out=np.zeros((*valid.shape,2,2),'f')
    block=out[1:-1,1:-1]
    block[active]=np.stack([first[active],other[active]],axis=1)
    return out


def lift(derivative,jac):
    return -np.einsum('...k,...kj->...j',derivative,jac)


def extract(albedo,w,px,opt=OPT):
    """Linear-RGB, achromatic bandpass. Protect chromatic and persistent dark features."""
    log=np.log(np.maximum(.00001,albedo))
    level=log@LUMA
    chroma=log-level[:,:,None]
    high=level-blur(level,opt['large']*px)
    color=np.linalg.norm(chroma-blur(chroma,1.83*px),axis=2)
    gate=smooth((opt['color_limit']-color)/opt['transition'])
    gate*=smooth((level-blur(level,4.61*px)+.29)/.153)
    band=blur(level,opt['small']*px)-blur(level,opt['large']*px)
    cap=opt['limit']
    return (w*gate*(cap*np.tanh(band/cap))*(.86+.14*smooth((high+.07)/.16))).astype('f')


def combine(base,offset,scale):
    """Add finite height slopes without changing the orientation of the local UV frame."""
    if (base.shape!=offset.shape or base.shape[-1]!=3 or
            min(np.min(n[...,2]) for n in (base,offset))<.21):
        raise ValueError('Folded tangent field')
    slopes=base[...,:2]/base[...,2:]+scale*offset[...,:2]/offset[...,2:]
    vec=np.concatenate((slopes,np.ones_like(base[...,2:])),axis=-1)
    return vec/np.maximum(.01,np.linalg.norm(vec,axis=-1,keepdims=True))


def calibration(step):
    return [dict(strip=bool(i),shift=offset) for i,offset in enumerate(
        [[0.,0.],[0.,0.],[step,0.],[-step,0.],[0.,step],[0.,-step]])]


def directional(stack,step):
    if len(stack)!=6 or step<.01 or not np.isfinite(stack).all():
        raise ValueError('Invalid paired tangent perturbations')
    return np.stack([stack[2]-stack[3],stack[4]-stack[5]],-1)*(.5/step)


def reliability(a,b):
    return smooth((a-.003)/.013)*smooth((a/np.maximum(b,.001)-.32)/.52)


def chart(parent,folder,view,opt=OPT):
    from .frequency import windows
    from .build_data import maps_for_surface
    from .ray_map import RESULT,exposure,recover
    from .generate_textures import png
    from .evaluate import sample_regions
    size=CONFIG['textures']['size']
    rect=windows(view,opt)['forehead']
    a,b,c,d=rect
    mask=sample_regions(view)['forehead'].astype('f')
    uv,weight=recover(exposure(RESULT,'bare'),(size,size))
    if weight.shape!=mask.shape:
        raise ValueError('Different sensor and reference map sizes')
    source=read(parent/'params.json')['material']['epidermis']['detail']
    if digest(CP/source['map'])!=source['sha']:
        raise ValueError('Missing tangent pattern')
    folder.mkdir(parents=True,exist_ok=True)
    with np.load(RESULT/'registered.npz') as data:
        locations=data['screen']
        u,v=locations.T
        keep=(u>=a-32)&(u<c+32)&(v>=b-32)&(v<d+32)&(data['trust']>.04)
        ids=data['index'][keep]
        loc=locations[keep]
        confidence=data['trust'][keep]
    if len(ids)<128:
        raise ValueError('Too few visible UV pixels for forehead detail')
    iy,ix=np.divmod(ids,size)
    x0=max(0,ix.min()-16);y0=max(0,iy.min()-16)
    x1=min(size,ix.max()+17);y1=min(size,iy.max()+17)
    shape=y1-y0,x1-x0
    cap=np.s_[y0:y1,x0:x1]
    sensor=np.zeros((*shape,2),'f')
    sensor[iy-y0,ix-x0]=loc
    trust=np.zeros(shape,'f')
    trust[iy-y0,ix-x0]=confidence*sample(mask,loc)
    dist=cv.distanceTransform((trust>.28).astype('uint8'),cv.DIST_L2,5)
    trust=smooth((dist-5.)/23.)*smooth(trust/.85)
    v,valid,_,_,_=maps_for_surface(parent)
    p=v[cap].copy()
    use=valid[cap]&(dist>1.)
    del v,valid
    # Map local tangent texel displacements to one millimetre in the cage.
    metric=jacobian(p,sensor,use)
    ok=(np.linalg.norm(metric,axis=(2,3))>.01)
    trust=trust*ok
    coords=uv[b:d,a:c]-[x0,y0]
    screen=sample(metric.reshape(*shape,4),coords).reshape(d-b,c-a,2,2)
    w=sample(trust,coords)*weight[b:d,a:c]
    scale=np.sqrt(len(ids)/((c-a+64)*(d-b+64)))
    base=load_rgb(parent/'albedo.png')
    area=linear(base[cap])
    fixed=extract(area,trust,scale,opt)
    strip=srgb(area*np.exp(-opt['probe_transfer']*fixed[:,:,None]))
    base[cap]=strip
    png(folder/'stripped.png',base,bits=16)
    np.savez_compressed(folder/'chart.npz',window=[x0,y0,x1,y1],position=p,valid=use,
                  chart=sensor-[a,b],weight=trust,component=fixed,sensitivity=screen,
                  sensor_weight=w)
    summary=dict(box=rect,window=[x0,y0,x1,y1],active=int(np.sum(trust>.2)),
                 known=float(np.mean(w>.31)),sensor_mm=np.percentile(np.linalg.norm(screen,axis=-1),[1,50,99]),
                 native=scale,component_rms=float(np.sqrt(np.average(fixed**2,weights=trust))),
                 source=digest(parent/'portrait.blend'),options=opt,
                 strip=digest(folder/'stripped.png'),chart=digest(folder/'chart.npz'))
    if summary['known']<.49:
        raise ValueError('Registration does not cover this forehead')
    write(folder/'chart.json',summary)
    return summary


def image_ref(path):
    return dict(file=str(path),sha=digest(path))


def measure(parent,folder,view,record,steps,angles,opt=OPT):
    from .runtime import blender
    folder.mkdir(exist_ok=True,parents=True)
    job=folder/'plan.json'
    info=dict(source=record['source'],opt=opt,seed=opt['seed']+(11 if angles else 0),
             box=record['box'],size=list(view['rgb'].shape[1::-1]),steps=steps,
             lights=[None]+(opt['raking_sources'] if angles else []))
    write(job,info)
    status=folder/'results.json'
    if not status.exists() or read(status)['job']!=digest(job):
        blender('Tangent photometry','probe_transfer',folder,file=parent/'portrait.blend',log=folder/'cycles.log')
    proofs=read(status)
    frames=[(j,i) for j in range(len(info['lights'])) for i in range(len(steps))]
    if proofs['job']!=digest(job) or len(proofs['frames'])!=len(frames):
        raise ValueError('Missing tangent lights')
    for (j,i),item in zip(frames,proofs['frames'],strict=True):
        if item!=dict(light=j,index=i,source=digest(job),sha=digest(folder/('L%d_%02d.png'%(j,i)))):
            raise ValueError('Invalid material render')
    return info


def capture(parent,folder,view,opt=OPT):
    if not (folder/'chart.json').exists():
        chart(parent,folder,view,opt)
    item=read(folder/'chart.json')
    if (item['source']!=digest(parent/'portrait.blend') or item['options']!=opt or
        item['strip']!=digest(folder/'stripped.png') or item['chart']!=digest(folder/'chart.npz')):
        raise ValueError('Stale chart or calibration')
    conditions=calibration(opt['normal_step'])
    for r in conditions:
        if r['strip']:
            r['albedo']=image_ref(folder/'stripped.png')
    return measure(parent,folder/'calibration',view,item,conditions,False,opt)


def transfer(parent,folder,view,opt=OPT):
    from .microrelief import tangent_normals
    from .slope_stereo import inverse,stencil
    from .generate_textures import png
    request=read(folder/'chart.json')
    shape=request['box']
    a,b,c,d=shape
    meta=dict(np.load(folder/'chart.npz'))
    ref=np.stack([load_rgb(folder/'calibration'/('L0_%02d.png'%i),(c-a,d-b))@LUMA for i in range(6)])
    w=meta['sensor_weight']
    # Estimate a derivative with respect to the actual per-texel tangent map.
    jac=directional(ref,opt['normal_step'])
    jac=.44*blur(jac,1.15)+.56*blur(jac,3.15)
    coeff=lift(jac,meta['sensitivity'])
    signal=np.linalg.norm(jac,axis=-1)
    finite=np.sqrt(blur((ref[0]-ref[1])**2,2.3))
    gate=reliability(signal,blur(signal,6.1))*smooth((finite-.003)/.015)*w
    # Only the component measured with the albedo perturbation is eligible.
    # This step sees no signed residual from the target photograph.
    residual=ref[0]-ref[1]
    depth=residual-blur(residual,3.46)
    z,stats=inverse(coeff,depth,gate,opt)
    height=(z-blur(z,4.8))*w
    slope=stencil(height,coeff)
    valid=meta['valid']
    disp=sample(height,meta['chart'],cv.INTER_CUBIC)*meta['weight']
    # The candidate slopes are gradients of a single scalar height field, in mm.
    offset=tangent_normals(meta['position'],disp,valid)
    proof=dict(optimizer=stats,height_rms_mm=np.sqrt(np.average(height**2,weights=w)),
             max_abs_mm=abs(disp).max(),weight=gate.mean(),eligible=int((gate>.11).sum()),
             derivative_median=np.median(signal[w>.2]),median_slope=np.median(np.linalg.norm(offset[valid,:2],axis=1)),
             predicted_contrast=1.-np.sqrt(np.average((depth-slope)**2,weights=w)/np.average(depth**2,weights=w)),
             albedo_delta=np.sqrt(np.average(depth**2,weights=w)))
    np.savez_compressed(folder/'slopes.npz',normal=offset,height=disp)
    write(folder/'inverse.json',proof)
    png(folder/'shading.png',np.vstack([ref[0],ref[1],ref[1]+slope]))
    return proof


def bake(parent,folder,output,gain,bend,opt=OPT):
    from .generate_textures import png
    with np.load(folder/'chart.npz') as data:
        x0,y0,x1,y1=data['window']
        box=np.s_[y0:y1,x0:x1]
        field=data['component']
    with np.load(folder/'slopes.npz') as data:
        normal=data['normal']
    detail=read(parent/'params.json')['material']['epidermis']['detail']
    if digest(CP/detail['map'])!=detail['sha']:
        raise ValueError('Tangent map is stale')
    output.mkdir(exist_ok=True,parents=True)
    # Write through native integer pixels, leaving untouched areas exactly unchanged.
    result={}
    for key,source in [('albedo',parent/'albedo.png'),('normal',CP/detail['map'])]:
        raw=cv.imread(str(source),cv.IMREAD_UNCHANGED)
        limit=np.iinfo(raw.dtype).max
        region=raw[box]
        image=region[:,:,::-1].astype('f')/limit
        if key=='albedo':
            local=np.exp(-opt['probe_transfer']*gain*field)
            value=srgb(linear(image)*local[:,:,None])
            selected=abs(field)>1.e-6
        else:
            selected=np.linalg.norm(normal[:,:,:2],axis=2)>1.e-6
            value=image.copy()
            change=combine(image[selected]*2.-1.,normal[selected],gain*bend)
            value[selected]=.5*change+.5
        delta=np.max(abs(value[selected]-image[selected]),axis=1)
        region[selected]=np.rint(np.clip(value[selected][:,::-1],0.,1.)*limit).astype(raw.dtype)
        path=output/('albedo.png' if key=='albedo' else 'micro_normal.png')
        if not cv.imwrite(str(path),raw,[cv.IMWRITE_PNG_COMPRESSION,2]):
            raise IOError('Texture encoding failed')
        result[key]=dict(**image_ref(path),touched=int(selected.sum()),p95_delta=np.percentile(delta,95))
    return result


def crosslight(parent,folder,view,opt=OPT):
    if not (folder/'calibration/results.json').is_file():
        capture(parent,folder,view,opt)
    if not (folder/'inverse.json').exists():
        transfer(parent,folder,view,opt)
    rows=[dict(gain=0.,bend=0.)]
    for i,(gain,bend) in enumerate(opt['transfer']):
        dst=folder/('test_%02d'%i)
        info=dst/'stats.json'
        if not info.exists():
            write(info,bake(parent,folder,dst,gain,bend,opt))
        rows.append(dict(gain=gain,bend=bend,**read(info)))
    record=read(folder/'chart.json')
    return measure(parent,folder/'compare',view,record,rows,True,opt)


def raking(a,b):
    """Shared and antisymmetric high frequencies under opposed test lights.

    These are response diagnostics, not a ground truth estimate of either
    pigment or relief. Most pigmented marks should stay attached to the skin.
    """
    if a.shape!=b.shape or a.ndim!=2 or not all(np.all(np.isfinite(x)) for x in (a,b)):
        raise ValueError('Unpaired raking samples')
    def band(v):
        y=np.log(v+.093)
        return blur(y,.54)-blur(y,2.13)
    x,y=band(a),band(b)
    rms=lambda v:np.sqrt(np.mean(v*v))
    shared=rms((x+y)*.5)
    opposed=rms((x-y)*.5)
    return dict(shared=shared,opposed=opposed,correlation=float(np.mean(x*y)/max(1.e-10,rms(x)*rms(y))),
             levels=[k.mean() for k in [a,b]],clipped=max(np.mean(k>.99) for k in [a,b]))


def select(rows):
    base=rows[0]
    candidates=[0]
    for i,x in enumerate(rows[1:],1):
        if (x['clip']<.005 and x['mean']<base['mean']+.006 and
            x['train']<base['train']*.996 and x['held']<=base['held']*1.015 and
            x['local']<base['local']+.0031 and x['detail']<base['detail']+.0027 and
            x['correlation']<base['correlation']-.016 and x['opposed']>=base['opposed']*.984 and
            x['power']<base['power']*1.11):
            candidates.append(i)
    return min(candidates,key=lambda i:rows[i]['train'])


def analysis(parent,folder,view,opt=OPT):
    from .frequency import stats,delta
    request=read(folder/'compare/plan.json')
    spec=read(folder/'chart.json')
    a,b,c,d=spec['box']
    size=(c-a,d-b)
    crop=np.s_[9:-9,9:-9]
    photo=view['rgb'][b:d,a:c].astype('f')[crop]/255.
    y=photo@LUMA
    def loss(source,test):
        detail=delta(stats(source),stats(test))
        return detail['loss'],detail
    rows=[]
    for i,row in enumerate(request['steps']):
        pictures=[load_rgb(folder/'compare'/('L%d_%02d.png'%(j,i)),size)[crop] for j in range(3)]
        s,t,u=[im@LUMA for im in pictures]
        side=raking(t,u)
        local=np.mean(abs(s-y))
        sharp=np.mean(abs(s-y-blur(s-y,1.94)))
        joint,rec=loss(y,s)
        def judge(ref,p):
            raw=loss(ref,p)[0]
            return raw+2.*np.mean(abs(ref-p))
        m=s.shape[1]//2
        train=judge(y[:,:m],s[:,:m])
        held=judge(y[:,m:],s[:,m:])
        rows.append(dict(index=i,train=train,held=held,local=local,detail=sharp,
                         mean=abs(np.mean(s-y)),spectral=rec,reference=joint,
                         power=np.sqrt(np.mean((s-blur(s,2.13))**2)),rake=side,
                         correlation=side['correlation'],opposed=side['opposed'],clip=side['clipped']))
    result=dict(measurements=rows,best=select(rows),source=digest(folder/'compare/results.json'),
                limit='Same-view material diagnosis. Opposing test lights measure change, not ground-truth BRDF.')
    write(folder/'light_test.json',result)
    return result


GATES=read(ROOT/'configs/crosslight.json')


class Unresolved(ValueError):
    """The strip and the lighting measurements do not support moving albedo contrast."""


def improved(a,b,opt=GATES):
    lo,hi=opt['power_bounds']
    return (b['mae']<a['mae']*(1.-opt['min_matched_gain']) and
            b['detail']<a['detail']*opt['max_detail_ratio'] and
            b['profile']<a['profile']*opt['max_profile_ratio'] and
            lo<b['power']/max(.000001,a['power'])<hi)


def proposal(parent,folder,cfg,view):
    """Estimate which neutral, high-frequency forehead variations were photographed under directional illumination. Measure the true shaded tangent response in Cycles. Transfer that component from pigment to an integrated microscopic normal field. Compare the same physical material under opposing lights before selecting."""
    import shutil
    from .frequency import windows
    lab=folder/'separation'
    cv.setNumThreads(4)
    try:
        windows(view,OPT)
    except ValueError as exc:
        raise Unresolved(str(exc)) from exc
    capture(parent,lab,view,OPT)
    if not (lab/'inverse.json').exists():
        transfer(parent,lab,view,OPT)
    result=read(lab/'inverse.json')
    if result['predicted_contrast']<GATES['minimum_recovery']:
        raise Unresolved('Poor transfer from fitted reflectance into surface gradients')
    jobs=crosslight(parent,lab,view,OPT)
    proof=analysis(parent,lab,view)
    best=proof['best']
    if best==0:
        raise Unresolved('No verified cross-lit skin response')
    row=jobs['steps'][best]
    for src,dest in [('albedo','albedo.png'),('normal','micro_normal.png')]:
        path=folder/dest
        shutil.copyfile(row[src]['file'],path)
        if digest(path)!=row[src]['sha']:
            raise ValueError('Map was altered between light tests')
    cfg['quality']=OPT['samples']
    detail=cfg['material']['epidermis']['detail']
    detail.update(map=str((folder/'micro_normal.png').relative_to(CP)),sha=row['normal']['sha'])
    study=read(lab/'chart.json')
    return dict(baseline=proof['measurements'][0],chosen=proof['measurements'][best],
         gain=row['gain'],bend=row['bend'],integrated=result,
         map_coverage=study['active'],fraction=study['known'],box=study['box'],
         provenance='Light-responsive slope inferred from the original albedo. No additional physical depth measurement or change of the actual mesh.',gate=GATES)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .frequency import delta,stats
    view=selected()[0]
    a,b,c,d=read(folder/'separation/chart.json')['box']
    region=np.s_[b+9:d-9,a+9:c-9]
    source=view['rgb'][region].astype('f')/255.
    target=source@LUMA
    def measure(path):
        image=load_rgb(path,view['rgb'].shape[1::-1])[region]
        y=image@LUMA
        return dict(mae=np.mean(abs(image-source)),power=np.std(y-blur(y,2.13)),
                    profile=delta(stats(target),stats(y))['loss'],
                    detail=np.mean(abs(y-target-blur(y-target,1.96))))
    r=[measure(place/'matched.png') for place in (parent,folder)]
    check=consistency(parent,folder,before,after,['forehead','skin'])
    valid=(check['aligned'][1]>check['aligned'][0]-GATES['max_shared_drop'] and
           check['dino'][1]<check['dino'][0]*GATES['max_dino_ratio'] and
           np.max(check['delta_e'][1]-check['delta_e'][0])<GATES['max_delta_e'])
    return valid and improved(*r),dict(actual_camera=r,**check)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .feedback import WORK
    cfg=read(WORK/read(WORK/'codes.json')['best']/'params.json')
    reason='' if cfg['material'].get('epidermis',{}).get('detail') else 'No registered microrelief'
    search(sys.modules[__name__],'codes','tangent_field','p129_shading','face front skin left45 bare_face',
                 reason,errors=(Unresolved,))
