"""Estimate continuous vascular colour and wetness across the lips in an anatomical chart."""
import cv2 as cv
import numpy as np
from .common import read,write,ROOT,CP,digest
from .feedback import WORK,load_rgb
from .regions import blur,smooth
from .whisker_field import boundaries
from .transport import LUMA
from . import spatial_pbr as pbr
from . import ray_map

OPT=read(ROOT/'configs/membrane.json')
LAB=CP/'25_material'


def sheet(y,x,top,seam,lower,px,mid,width):
    """Place the contact line at v=0 and follow the two independently measured rolls."""
    interior_upper=np.minimum(0.,(y-seam)/px)
    interior_lower=np.maximum(0.,(y-seam)/px)
    up=np.maximum(5.2,(seam-top)/px)
    down=np.maximum(5.2,(lower-seam)/px)
    # Continuous, monotone chart. The neighbouring cutaneous regions extend
    # beyond the upper and lower boundaries with a common physical scale.
    v=(np.maximum(-up,interior_upper)*27./up+np.minimum(0.,interior_upper+up)+
       np.minimum(down,interior_lower)*32./down+np.maximum(0.,interior_lower-down))
    distance=abs(y-seam)/px
    side=smooth((1.066-abs(x-mid)/width)/.204)
    inside=smooth(((y-top)/px+29.)/12.)*smooth(((lower-y)/px+26.)/13.)
    support=smooth((distance-2.)/4.36)*inside*side
    return v.astype('f'),support.astype('f')


def training(mask,surface,visible,openness,px,block):
    y,x=np.ogrid[:mask.shape[0],:mask.shape[1]]
    k=max(3,round(px*block))
    hold=(x//k+3*(y//k))%7==2
    available=smooth((surface-.29)/.65)*smooth((visible-.45)/.45)
    smooth_field=blur(openness,1.24*px)
    passable=smooth((openness-.56)/.398)*smooth((smooth_field-.37)/.55)
    trust=available*mask*passable
    apply=mask*available*smooth((smooth_field-.174)/.65)
    return trust*(~hold),trust*hold,apply


def scores(target,img,w,px):
    """Separate the contact falloff from agreement in the two chromatic axes."""
    if w.sum()<15.:
        raise ValueError('No support in this lip section')
    def avg(z):
        return float(np.average(z,weights=w))
    diff=img-target
    light=diff@LUMA
    chroma=diff-light[:,:,None]
    v=blur(light,1.14*px)
    dy=cv.Sobel(v,cv.CV_32F,0,1,scale=.125)*px
    dx=cv.Sobel(v,cv.CV_32F,1,0,scale=.125)*px
    edge=avg(np.hypot(dx,dy))
    color=avg(abs(chroma).mean(2))
    tone=avg(abs(light))
    broad=avg(abs(blur(light,5.54*px)))
    return dict(tone=tone,chroma=color,edge=edge,broad=broad,
           loss=tone+.954*color+.823*edge+.579*broad)


def predict(image,jac,field):
    return np.clip(image+np.einsum('hwci,hwi->hwc',jac,field),0.,1.)


def lattice(x,v):
    a=v-v.min()
    xy=np.c_[x.ravel(),a.ravel()]
    return pbr.lattice(xy,(x.max(),a.max()),1.)[0]


def bounded_tone(values,chroma,tone):
    level=values[:,:,:3].mean(2,keepdims=True)
    out=values.copy()
    out[:,:,:3]=tone*np.tanh(level/tone)+chroma*np.tanh((values[:,:,:3]-level)/chroma)
    return out


def decide(previous,now):
    return bool(now['loss']<previous['loss'] and now['edge']<=previous['edge']*1.06+.00017
        and now['chroma']<=previous['chroma']*1.036 and now['tone']<previous['tone']*1.01)


def bounds(view):
    ann=view['ann']
    lip=ann['lip_upper']
    px=view['row']['face_width_px']/710.
    a,c=lip[0][0],lip[-1][0]
    mid=(a+c)/2.
    width=(c-a)/2.
    x0=max(0,int(a-33*px))
    y0=max(0,int(np.min(np.array(lip)[:,1])-45*px))
    x1=min(view['rgb'].shape[1],int(c+33*px))
    y1=min(view['rgb'].shape[0],int(np.max(np.array(ann['lip_lower'])[:,1])+43*px))
    y,x=np.mgrid[y0:y1,x0:x1].astype('f')
    top,seam,bottom=[boundaries(ann[key],x[0])[None,:] for key in ['lip_upper','lip_seam','lip_lower']]
    v,mask=sheet(y,x,top,seam,bottom,px,mid,width)
    regions=dict(bow=v<-27.,upper=(v>=-27.)&(v<0.),lower=(v>=0.)&(v<=32.),base=v>32.)
    return np.s_[y0:y1,x0:x1],px,x-x0,v,mask,regions


def settings(opt):
    return dict(read(ROOT/'configs/spatial-pbr.json'),**opt['capture'],**opt['solver'])


def illumination(parent,directory,opt):
    """Perform signed perturbations of all eight material responses at the registered pose."""
    from .analyze_photos import selected
    from .rebalance import absolute_gain
    from .generate_textures import png
    directory.mkdir(exist_ok=True,parents=True)
    request=dict(fit=digest(parent/'portrait.blend'),options=opt,registration=digest(ray_map.RESULT/'registered.npz'))
    stamp=directory/'source.json'
    done=directory/'data.json'
    if stamp.exists() and read(stamp)!=request:
        raise ValueError('Previous response registered to a different surface')
    if done.exists():
        for key,sha in read(done)['data'].items():
            if digest(directory/key)!=sha:
                raise ValueError('Damaged response data')
        return read(done)
    write(stamp,request)
    cfg=settings(opt)
    where=pbr.capture(parent,directory,cfg)
    view=selected()[0]
    avg,jac,delta=pbr.measure(where,read(parent/'params.json')['camera'],cfg)
    h,w=avg.shape[:2]
    scale=view['row']['face_width_px']/710.*w/view['rgb'].shape[1]
    area,cast,parts=pbr.resized_mask(view,(w,h))
    pred=np.einsum('hwci,i->hwc',jac,np.array(cfg['test'],'f'))
    compare=[blur(v,scale*2.01) for v in [pred,delta]]
    checks={key:pbr.check_differential(*compare,m*area) for key,m in parts.items()
            if (m*area).sum()>178.}
    stable=pbr.trust_map(checks,parts)
    with np.load(ray_map.RESULT/'registered.npz') as f:
        uv=absolute_gain(f['screen'],f['trust'],view['rgb'].shape[:2],(h,w),.98*scale)
    with np.load(ray_map.RESULT/'visibility.npz') as f:
        cut=cv.resize(f['surface'],(w,h),interpolation=cv.INTER_AREA)
        fibre=cv.resize(f['fibre'],(w,h),interpolation=cv.INTER_AREA)
    np.save(directory/'response.npy',jac)
    np.savez(directory/'support.npz',projection=uv,visible=cut,fibre=fibre,regions=stable)
    png(directory/'surface.png',np.dstack([uv,cut,fibre]))
    png(directory/'sensitivity_check.png',.5+(compare[0]-compare[1])*7.)
    files={k:digest(directory/k) for k in ['response.npy','support.npz']}
    response=dict(origin=parent.name,checks=checks,data=files,metadata=digest(stamp),
      detail='Checks on another pair of fully rendered material perturbations, measured with spectral lighting and hair.')
    write(done,response)
    return response


def region_map(folder,chart,shape):
    """Evaluate a differential at original photograph resolution on a small ROI."""
    block,px,x,v,mask,regions=chart
    field=np.load(folder/'response.npy',mmap_mode='r')
    h,w=field.shape[:2]
    y0,x0=block[0].start,block[1].start
    y,x=np.mgrid[y0:block[0].stop,x0:block[1].stop]
    xy=(np.dstack([x,y])+.5)*np.array([w,h])/np.array(shape[::-1])-.5
    from .raster import sample
    def gather(im):
        return sample(im,xy)
    jac=gather(field.reshape(h,w,-1)).reshape(*v.shape,3,8)
    with np.load(folder/'support.npz') as f:
        visibility,surface,fibre=[gather(f[key]) for key in ('projection','visible','fibre')]
    return jac,visibility,surface,fibre


def piecewise(src,img,w,regions,px):
    return {k:scores(src,img,w*m,px) for k,m in regions.items() if (m*w).sum()>42.}


def calibrate(parent,folder,view,opt=OPT,radiance=LAB):
    from .generate_textures import png
    cv.setNumThreads(6)
    chart=bounds(view)
    block,px,x,v,mask,regions=chart
    source=view['rgb']
    src=source[block].astype('f')/255.
    prior=load_rgb(parent/'matched.png',source.shape[1::-1])[block]
    jac,cover,skin,fibre=region_map(radiance,chart,source.shape[:2])
    limit=opt['hold_highlights']
    # Reject specular outliers. No brightness transfer from the oral cavity,
    # occluding shafts or their immediate surroundings.
    suitable=1.-smooth((np.maximum(src.max(2),prior.max(2))-limit)/.073)
    train,test,blend=training(mask*suitable,skin,cover,fibre,px,opt['holdout'])
    if np.sum(test)<218:
        raise pbr.DifferentialFailure('Insufficient lip exposure outside the fitting tiles')
    scale=(cover*blend).astype('f')
    K=jac*scale[:,:,None,None]
    support=np.flatnonzero(train>.031)
    rng=np.random.default_rng(opt['capture']['seed'])
    ids=rng.choice(support,min(len(support),opt['active']),replace=False)
    # Paired response and spatial derivative rows share a single bounded material field.
    response,goals,weights=pbr.statistics(prior,src,K,train,ids,px)
    dx,dy=opt['spacing']
    a=x/(px*dx)
    b=(v-v.min())/dy
    A=lattice(a,b)
    shape=tuple(1+int(np.ceil(t)) for t in (b.max(),a.max()))
    selected=A[np.repeat(ids,goals.shape[1])]
    settings0=settings(opt)
    result,stats=pbr.estimate(selected,shape,response.reshape(-1,8),goals.ravel(),
                         (weights*train.ravel()[ids,None]).ravel(),settings0)
    interpolated=(A@result).reshape(*x.shape,8).astype('f')
    field=bounded_tone(interpolated,opt['tint_bound'],opt['tone_bound'])*blend[:,:,None]
    measures=lambda img:dict(**scores(src,img,test,px),regions=piecewise(src,img,test,regions,px))
    initial=measures(prior)
    rows=[]
    for pressure in opt['pressure']:
        guess=predict(prior,jac,field*(pressure*cover)[:,:,None])
        rows.append(dict(scale=pressure,**measures(guess)))
    best=min(rows,key=lambda row:row['loss'])
    if not decide(initial,best):
        raise pbr.DifferentialFailure('The lip differential fails to generalize')
    field*=best['scale']
    grid=np.zeros((*source.shape[:2],8),'f')
    grid[block]=field
    np.savez_compressed(folder/'fields.npz',grid=grid,check=test,fit=train,opacity=fibre)
    png(folder/'lip_color.png',.49+.523*field[:,:,:3])
    png(folder/'lip_pbr.png',.49+.523*field[:,:,3:6])
    png(folder/'earlier.png',prior)
    png(folder/'expected.png',predict(prior,jac,field*cover[:,:,None]))
    png(folder/'regions.png',np.dstack([test,train,blend]))
    report=dict(earlier=initial,candidates=rows,selected=best,fit=stats,
            hold_pixels=int((test>.16).sum()),response=digest(radiance/'data.json'))
    write(folder/'chart.json',report)
    return report


def proposal(parent,folder,cfg,view):
    """Measure skin emission through the real lens and hair. In a chart curved along both vermilion borders, fit linearly independent perturbations of colour, roughness, shine, scattering, normals and the thin film. Maintain the lip separation and exclude the moustache."""
    response=illumination(parent,LAB,OPT)
    if not response['checks'].get('lips',{}).get('accepted'):
        raise pbr.DifferentialFailure('Lip derivatives failed verification')
    map_info=ray_map.install(parent,folder)
    if not (folder/'chart.json').exists():
        calibrate(parent,folder,view)
    change=pbr.apply(parent,folder,cfg,settings(OPT),view)
    return dict(estimate=read(folder/'chart.json'),surfaces=change,options=OPT,
               uv=map_info['regions'].get('lips'),controls=response['checks']['lips'])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    v=selected()[0]
    block,px,x,tissue,mask,regions=bounds(v)
    src=v['rgb'][block].astype('f')/255.
    with np.load(folder/'fields.npz') as f:
        test=f['check']
    def measure(p):
        image=load_rgb(p/'matched.png',v['rgb'].shape[1::-1])[block]
        return dict(**scores(src,image,test,px),regional=piecewise(src,image,test,regions,px))
    old,new=map(measure,[parent,folder])
    other=consistency(parent,folder,before,after,['lips','beard'])
    improved=decide(old,new)
    ok=improved and other['dino'][1]<other['dino'][0]*1.032 and (
       other['delta_e'][1,0]<other['delta_e'][0,0] or other['regional'][1,0]<other['regional'][0,0])
    return bool(ok),dict(improved=improved,old=old,new=new,**other)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .analyze_photos import selected
    reason='' if 'lip_upper' in selected()[0]['ann'] else 'No reference vermilion boundaries'
    search(sys.modules[__name__],'whiskers','membrane','p100_borders','front face bare_face right45',reason,
            errors=(pbr.DifferentialFailure,))
