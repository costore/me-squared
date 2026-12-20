"""Test a pretrained indoor material estimator against a reconstruction with known Cycles inputs."""
import cv2 as cv
import numpy as np
from scipy.stats import spearmanr
from .common import CONFIG,CP,TEX,read,write
from .feedback import WORK,load_rgb
from .intrinsic_light import compute,low_band
from .intrinsic import gray
from .reflectance import render_uv,protected
from .regions import linear,srgb,masks,inflate,safe_skin
from .generate_textures import load_level,png
from .reconstruct_face import restore
from .analyze_photos import selected

FOLDER=CP/'17_material'
OPT=CONFIG['appearance']


def split(raw):
    if raw.ndim!=4 or raw.shape[0]!=2 or raw.shape[3]!=3 or not np.isfinite(raw).all():
        raise ValueError('Expected finite albedo and stacked material maps')
    rgb,brdf=np.clip(raw.astype('f'),0.,1.)
    return linear(rgb),brdf[:,:,0],brdf[:,:,1]


def holdout(prediction,truth,support,block):
    """Calibrate affine bias on spatially disjoint patches and compare to a constant median."""
    if np.count_nonzero(support)<250:
        return dict(compatible=False,reason='Insufficient visible skin')
    y,x=np.nonzero(support)
    a=prediction[y,x].astype(float)
    b=truth[y,x].astype(float)
    validation=(x//block+3*(y//block))%5<2
    fit=~validation
    counts=dict(fit_count=int(fit.sum()),holdout_count=int(validation.sum()))
    if (min(counts.values())<72 or not np.isfinite(a+b).all() or
             np.std(a[fit])<.001 or np.std(b[validation])<.001 or np.std(a[validation])<.001):
        return dict(**counts,compatible=False,reason='Insufficient variation or held-out support')
    median=np.median(b[fit])
    train=np.stack([a[fit],np.ones(int(fit.sum()))],1)
    obs=b[fit]
    w=np.ones_like(obs)
    for _ in range(8):
        beta=np.linalg.lstsq(train*w[:,None],obs*w,rcond=None)[0]
        residual=train@beta-obs
        sigma=max(.001,float(1.68*np.median(abs(residual))))
        w=1./np.sqrt(1.+(residual/(1.62*sigma))**2)
    baseline=np.median(abs(b[validation]-median))
    predicted=a[validation]*beta[0]+beta[1]
    error=np.median(abs(predicted-b[validation]))
    corr=float(spearmanr(a[validation],b[validation]).statistic)
    ratio=float(error/max(.00001,baseline))
    good=(corr>OPT['minimum_rank'] and ratio<=OPT['maximum_error_ratio'] and .13<beta[0]<4.)
    return dict(**counts,compatible=bool(good),slope=beta[0],offset=beta[1],rank=corr,mae=error,
       median_baseline=baseline,ratio=ratio)


def known(folder):
    cam=restore(CP/'03_relief')[0].cameras[0]
    v,_,q,uv=load_level(0,1)
    v+=np.load(folder/'delta.npy')
    m=read(folder/'params.json')['material']
    rp=folder/'roughness.png'
    rough=gray(rp if rp.is_file() else TEX/'roughness.png')*m['roughness']
    base=linear(load_rgb(folder/'albedo.png'))
    image,ok=render_uv(v,q[:11144*4],uv[:11144*4],cam,np.dstack([base,rough]))
    return image[:,:,:3],image[:,:,3],ok


def study(view,parent,work=FOLDER):
    info=read(work/'inputs.json')
    x0,y0,x1,y1=info['rect']
    area=np.s_[y0:y1,x0:x1]
    px=view['row']['face_width_px']/710.
    pigment,rough,valid=known(parent)
    support=safe_skin(masks(view),px)*valid*(1.-inflate(protected(view),8.75*px))
    support=support[area].astype('f')
    block=max(9,int(px*OPT['block_px']))
    stability={}
    chosen={}
    for key in ('observed','rendered'):
        samples=[split(np.load(work/f'{key}_{i}.npy')) for i in range(len(OPT['resolutions']))]
        a,r,m=(np.median(np.stack(x),0) for x in zip(*samples))
        scatter=np.std([x[1] for x in samples],0)
        good=(support>.69)
        stability[key]=dict(metallic_median=np.median(m[good]),dispersion=np.median(scatter[good]),
            roughness_p05_median_p95=np.percentile(r[good],[5,50,95]))
        chosen[key]=(a,r,m)
        np.savez_compressed(work/(key+'.npz'),albedo=a,roughness=r,metalness=m,sigma=scatter,support=support)
        for name,field in [('albedo',srgb(a)),('roughness',r),('metalness',m)]:
            png(work/(key+'_'+name+'.png'),field,16)
    a,r,m=chosen['rendered']
    mask=(support>.80)
    def field(x):
        return low_band(x,support,4.75*px)
    linear_luma=lambda x:x@np.array([.2126,.7152,.0722],dtype='f')
    interval=holdout(field(r),field(rough[area]),mask,block)
    contrast=holdout(field(np.log(.012+linear_luma(a))),
                field(np.log(.012+linear_luma(pigment[area]))),mask,block)
    png(work/'known_roughness.png',np.clip(rough[area],0.,1.),16)
    png(work/'known_albedo.png',srgb(pigment[area]),16)
    use=interval['compatible'] and all(x['metallic_median']<.18 and x['dispersion']<.135
                                      for x in stability.values())
    record=dict(parent=parent.name,compatible=bool(use),albedo_test=contrast,roughness_test=interval,
             stability=stability,checks='Block holdout against input maps on a rendered control. Assesses usefulness as a weak prior only.',
             measured_pixels=int(mask.sum()),block=block)
    if not use:
        record.update(reason='Roughness transfer did not meet the held-out or stability gate. Use measured Cycles material response.')
    write(work/'validation.json',record)
    print(record,flush=True)
    return record


def main():
    FOLDER.mkdir(exist_ok=True)
    parent=WORK/read(WORK/'aperture.json')['best']
    if not OPT['enabled']:
        write(FOLDER/'validation.json',dict(parent=parent.name,compatible=False,reason='Disabled by configuration'))
        return
    view=selected()[0]
    try:
        compute(view,parent,FOLDER,'appearance')
        study(view,parent)
    except (OSError,RuntimeError,ValueError) as ex:
        write(FOLDER/'validation.json',dict(parent=parent.name,compatible=False,reason=str(ex),
              fallback='Use physical Cycles material response instead of the neural material prior'))
        print('Prior unavailable',str(ex))


if __name__=='__main__':
    main()
