"""Backtrack a joint lighting proposal using actual radiance endpoints and two skin Jacobians."""
import numpy as np

from .common import CP, ROOT, read, write, digest
from . import spatial_pbr as pbr
from .practicals import sections, darkness, scan, to_linear, to_display
from .regions import blur, smooth
from .feedback import WORK, load_rgb
from .transport import LUMA

OPT=read(ROOT/'configs/rebalance.json')
MEASURED=CP/'22_relight'
ENDPOINT=WORK/'p85_transport'


def mix_sources(first,second,amount):
    """Blend flux per channel. Coincident emitters and ambient worlds must merge exactly once."""
    if not 0.<=amount<=1.:
        raise ValueError('A convex light mixture is required')
    lamps={}
    for arr,factor in [(first,1.-amount),(second,amount)]:
        for s in arr:
            key=None if s['position'] is None else (tuple(s['position']),tuple(s['target']),s['diameter'])
            item=lamps.setdefault(key,[s,np.zeros(3)])
            item[1]+=np.asarray(s['color'])*s['energy']*factor
    result=[]
    for i,(old,rgb) in enumerate(lamps.values()):
        if np.min(rgb)<0. or not np.all(np.isfinite(rgb)):
            raise ValueError('Negative or nonfinite emitter')
        if np.max(rgb)>1.e-8:
            source=dict(old,energy=float(rgb.max()),color=(rgb/rgb.max()).tolist(),path='%02d.exr'%i)
            result.append(source)
    return result


def absolute_gain(coords,weight,source,target,spread=1.36):
    """Backproject the actual sensitivity of the visible UV atlas. Coordinates at pixel centres."""
    h,w=target
    x,y=((coords+.5)*(np.array(target[::-1])/source[::-1])-.5).T
    use=(x>=-.5)&(y>=-.5)&(x<w-.5)&(y<h-.5)
    x,y=x[use],y[use]
    a=np.floor(x).astype('i')
    b=np.floor(y).astype('i')
    den=np.zeros(h*w,'f')
    num=den.copy()
    gain=smooth(weight[use]/.93)
    for i,j in [(0,0),(0,1),(1,0),(1,1)]:
        ids=((b+j).clip(0,h-1)*w+(a+i).clip(0,w-1))
        value=np.abs((1.-i-x+a)*(1.-j-y+b))
        den+=np.bincount(ids,value,minlength=h*w)
        num+=np.bincount(ids,value*gain,minlength=h*w)
    mass=blur(den.reshape(h,w),spread)
    return np.clip(blur(num.reshape(h,w),spread)/np.maximum(.005,mass),0.,1.)


def interpolate(a,b,cam0,cam1,t):
    """Evaluate a secant in linear optical space, then apply the interpolated response curve."""
    unpack=lambda f,c:to_linear(f,c['gamma'],c['exposure'])
    out=dict(cam0)
    for k in ['gamma','exposure']:
        out[k]=cam0[k]*(1.-t)+cam1[k]*t
    values=(1.-t)*unpack(a,cam0)+t*unpack(b,cam1)
    return to_display(values,out['gamma'],out['exposure']),out


def control_mask(size,block,coords,held_lines):
    h,w=size
    i,j=np.ogrid[:h,:w]
    hold=((i//block+2*(j//block))%8==1)
    xy=np.floor(coords[held_lines]).astype('i').reshape(-1,2)
    for dx in (0,1):
        for dy in (0,1):
            hold[(xy[:,1]+dy).clip(0,h-1),(xy[:,0]+dx).clip(0,w-1)]=True
    return hold


def rank(base,rows,flags):
    candidates=[r for r in rows if r['held']<base['held']*flags['detail_guard']
              and r['tint']<base['tint']*flags['chroma_guard']]
    return min(candidates or rows,key=lambda r:r['cost'])


def settings(options):
    return dict(read(ROOT/'configs/spatial-pbr.json'),**options['capture'])


def sensitivity(root,directory,cam,opt):
    source=directory/'sensitivity'
    record=read(source/'schedule.json')
    if record['scene']!=digest(root/'portrait.blend'):
        raise ValueError('Mismatched endpoint')
    settings=record['options']
    if any(settings[k]!=opt[k] for k in ['units','percent','channels','test']):
        raise ValueError('Mismatched perturbation units')
    return pbr.measure(source,cam,settings)


def endpoints(view,source,opt):
    """Estimate the same differential at two physically rendered illumination conditions."""
    import cv2 as cv
    MEASURED.mkdir(exist_ok=True)
    pbr.capture(ENDPOINT,MEASURED,opt)
    measured=[]; tests=[]
    for root,directory in [(source,ENDPOINT),(ENDPOINT,MEASURED)]:
        cam=read(root/'params.json')['camera']
        average,J,delta=sensitivity(root,directory,cam,opt)
        h,w=average.shape[:2]
        area,cast,region=pbr.resized_mask(view,(w,h))
        scale=w/view['rgb'].shape[1]
        px=view['row']['face_width_px']/710.*scale
        predict=np.einsum('hwci,i->hwc',J,np.asarray(opt['test'],'f'))
        pair=[blur(x,2.38*px) for x in (predict,delta)]
        check={k:pbr.check_differential(*pair,m*area) for k,m in region.items() if (m*area).sum()>177}
        tests.append(check)
        measured.append((J,pbr.trust_map(check,region)))
    write(MEASURED/'endpoints.json',tests)
    # Only trust positions which respond on BOTH separate series of signed tests.
    trust=np.minimum(*[blur(m,2.71*px) for _,m in measured])
    margin=smooth((blur(np.clip(area*trust,0.,1.),4.21*px)-.036)/.536)
    support=pbr.suppress(np.broadcast_to(margin[:,:,None],(h,w,8)),cast).astype('f')
    with np.load(ENDPOINT/'registered.npz') as reg:
        gain=absolute_gain(reg['screen'],reg['trust'],view['rgb'].shape[:2],(h,w),2.19*px)
    return [J for J,_ in measured],gain,support,region,px,area*trust


def summary(source,pix,parts,validation,px,lines,opts):
    coord,u=lines
    def depth(rgb):
        return darkness(scan(blur(rgb@LUMA,1.86*px),coord),u)
    total,zones=pbr.score(source,pix,parts,validation,px)
    shadow=np.abs(depth(pix)-depth(source)).mean()
    chroma=blur(pix-source,4.12*px)
    tint=np.average(abs(chroma-chroma.mean(2,keepdims=True)).mean(2),weights=validation)
    saturation=np.maximum(0.,pix.max(2)-np.maximum(.939,source.max(2)))
    glare=np.average(saturation**2,weights=validation)/.035**2
    return dict(held=total,zones=zones,shadow=shadow,tint=tint,glare=glare,
            cost=total+opts['contrast_weight']*shadow+.37*tint+glare*opts['glare_weight'])


def calibrate(parent,folder,view,source,config=OPT):
    """Recover common controls along a measured illumination secant with explicit UV visibility."""
    import cv2 as cv
    from .generate_textures import png
    cv.setNumThreads(5)
    opt=settings(config)
    (Ja,Jb),uv,support,parts,px,weight=endpoints(view,source,opt)
    h,w=uv.shape
    resize=lambda z:cv.resize(z,(w,h),interpolation=cv.INTER_AREA)
    src=resize(view['rgb'].astype('f')/255.)
    path=folder/'estimate'
    path.mkdir(exist_ok=True)
    prior=load_rgb(parent/'matched.png',(w,h))
    visible=uv[:,:,None]*support
    a,b=[read(p/'params.json') for p in [source,ENDPOINT]]
    y0,y1=[load_rgb(p/'matched.png',(w,h)) for p in [source,ENDPOINT]]
    with np.load(ENDPOINT/'fields.npz') as f:
        mix_field=f['grid']
    coord,_,u,_=sections(view['ann']['cast_shadow_bands'],w/view['rgb'].shape[1])
    checks=(np.arange(len(coord))//3)%5==1
    held=control_mask(uv.shape,opt['holdout_block'],coord,checks)
    testing=weight*held
    training=weight*uv*(~held)
    available=np.flatnonzero(training>.047)
    probability=np.sqrt(training.ravel()[available].astype('d'))
    rng=np.random.default_rng(opt['seed'])
    ids=rng.choice(available,min(len(available),opt['site_count']),replace=False,p=probability/probability.sum())
    coords=np.c_[ids%w,ids//w]
    assess=lambda pix:summary(src,pix,parts,testing,px,(coord[checks],u),config)
    start=assess(prior)
    rows=[]
    spacing=px*opt['spacing_px']
    stamp=dict(source=digest(source/'portrait.blend'),target=digest(ENDPOINT/'portrait.blend'),
        parent=digest(parent/'matched.png'),options=config)
    for i,t in enumerate(config['mix']):
        name=path/('%02d.json'%i)
        array=name.with_suffix('.npy')
        if name.exists() and array.exists() and read(name).get('meta')==stamp and digest(array)==read(name).get('sha'):
            rows+=read(name)['fits']
            continue
        midpoint,cam=interpolate(y0,y1,a['camera'],b['camera'],t)
        # Preserve the measured difference due to the latest eyelash, hair and skin trials.
        est=np.clip(prior+midpoint-y0,0.,1.)
        K=((1.-t)*Ja+t*Jb)*visible[:,:,None,:]
        response,target,importance=pbr.statistics(est,src,K,training,ids,px)
        matrix,shape=pbr.lattice(np.repeat(coords,target.shape[1],axis=0),(w,h),spacing)
        values=importance*training.ravel()[ids,None]
        coefficients,fit=pbr.estimate(matrix,shape,response.reshape(-1,8),target.ravel(),values.ravel(),opt)
        delta=pbr.dense(coefficients,shape,(w,h),spacing)
        change=np.einsum('hwci,hwi->hwc',K,delta)
        np.save(array,delta*support)
        results=[]
        for j,pressure in enumerate(config['scales']):
            trial=np.clip(est+pressure*change,0.,1.)
            results.append(dict(**assess(trial),i=i,mix=t,pressure=pressure,camera=cam))
        chosen=rank(start,results,config)
        png(name.with_suffix('.png'),np.clip(est+chosen['pressure']*change,0.,1.))
        write(name,dict(meta=stamp,fit=fit,fits=results,sha=digest(array)))
        rows+=results
        print('Measured relighting',t,'loss',chosen['cost'],'blocks',chosen['held'],
              'shadow',chosen['shadow'],'tint',chosen['tint'],flush=True)
    best=rank(start,rows,config)
    field=np.load(path/('%02d.npy'%best['i']))*best['pressure']+mix_field*best['mix']
    np.savez(folder/'fields.npz',grid=field,hold=held,weight=weight)
    png(folder/'fitted.png',.5+.49*field[:,:,:3])
    png(folder/'envelope.png',np.dstack([uv,support[:,:,0],held]))
    result=dict(meta=stamp,initial=start,best=best,rows=rows,checks=read(MEASURED/'endpoints.json'),
          color_lighting=best['cost']<start['cost'],control_sites=int((testing>.045).sum()),
          camera=best['camera'],lights=mix_sources(a['light']['calibrated'],b['light']['calibrated'],best['mix']))
    write(folder/'balance.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Test an intermediate spectrum of the actual lamps. Re-measure material derivatives after relighting, then optimize skin with a spatial approximation of the live UV coverage. Use the measured endpoint exposures only to predict forward responses, never as textures."""
    source=WORK/read(ENDPOINT/'changes.json')['parent']
    path=folder/'balance.json'
    if not path.is_file():
        calibrate(parent,folder,view,source)
    result=read(path)
    if result['meta']['parent']!=digest(parent/'matched.png') or result['meta']['options']!=OPT:
        raise ValueError('Illumination estimates no longer match this capture')
    cfg['camera']=result['camera']
    cfg['light']['calibrated']=result['lights']
    opt=settings(OPT)
    maps=pbr.apply(parent,folder,cfg,opt,view)
    return dict(estimate=result['best'],previous=result['initial'],options=opt,lighting=len(result['lights']),
                mixing=OPT,maps=maps)


def summarize_fit(folder,balance):
    """Expose the held-block and profile objective to the shared relighting comparison."""
    def score(key):
        return dict(balance[key],loss=balance[key]['cost'])
    write(folder/'solution.json',dict(before=score('initial'),fit=score('best'),
              objective='balance.json cost on held controls, including glare and tint regularization'))


def criterion(parent,folder,before,after):
    from .irradiance import criterion as light
    summarize_fit(folder,read(folder/'balance.json'))
    skinned,skin=pbr.criterion(parent,folder,before,after)
    lit,illumination=light(parent,folder,before,after)
    s,t=illumination['baseline'],illumination['rendered']
    chosen=read(folder/'balance.json')
    shadow=t['signed_contrast_mae']<s['signed_contrast_mae']*.936 and t['loss']<s['loss']
    patch=skin['dino']
    passed=(shadow and skinned and patch[1]<patch[0]*OPT['patch_guard'] and
        skin['aligned'][1]>skin['aligned'][0]-OPT['alignment_guard'] and
        chosen['color_lighting'])
    return bool(passed),dict(held_material=skinned,rays=lit,shadow=shadow,appearance=skin,transport=illumination)


def eligible(parent):
    if not (ENDPOINT/'solution.json').exists():
        return 'No material/light endpoints from the angular study'
    origin=WORK/read(ENDPOINT/'changes.json')['parent']
    if digest(parent/'albedo.png')==digest(ENDPOINT/'albedo.png'):
        return 'Joint endpoint already active'
    if any(digest(parent/k)!=digest(origin/k) for k in ['albedo.png','optics.npz','delta.npy']):
        return 'Calibration geometry or pigment no longer matches'
    return ''


def main():
    import sys
    from .surface_pass import search
    parent=WORK/read(WORK/'cuticle.json')['best']
    write(MEASURED/'eligibility.json',dict(source=parent.name,reason=eligible(parent)))
    search(sys.modules[__name__],'cuticle','rebalance','p92_eclipse','front left45 right45 eye face skin',
           eligible(parent),errors=(pbr.DifferentialFailure,))


if __name__=='__main__':
    main()
