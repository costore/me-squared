"""Monocular cross-check. Relative depth has no metric ground truth here.

The network is run on both images. Estimate unknown disparity scale and
shift on reliable regions, compare residuals at several input scales, then
allow only small, smooth movements along existing calibrated camera rays.
"""
import os,sys
from pathlib import Path
import cv2 as cv
import numpy as np
from .common import CP,CONFIG,read,write,REPORT
from .bootstrap import prepare_depth
from .runtime import execute
from .raster import rasterize,interpolate,sample
from .generate_textures import load_level
from .reconstruct_face import restore
from .regions import masks,safe_skin,smooth,blur,inflate
from .face_model import triangulate
from .analyze_photos import selected

DEPTH=CP/'depth'
SPEC=CONFIG['depth']


def align(disparity,geometry,weight):
    valid=(weight>.05)&(geometry>1)&(geometry<6000)&np.isfinite(disparity)
    x=disparity[valid].astype(float)[::7]
    y=1000./geometry[valid][::7]
    if len(x)<32 or x.std()<1.e-6:
        raise ValueError('Insufficient samples for inverse-depth calibration')
    weight=weight[valid].astype(float)[::7]
    a=np.stack([x,np.ones_like(x)],1)
    robust=weight.copy()
    for _ in range(12):
        w=np.sqrt(robust)
        fit=np.linalg.lstsq(a*w[:,None],y*w,rcond=1.e-9)[0]
        residual=np.abs(y-a@fit)
        sigma=max(.0012,float(np.median(residual)*1.4826))
        robust=weight/(1+(residual/(2.*sigma))**2)
    pred=1000./np.maximum(.1,disparity*fit[0]+fit[1])
    return pred,dict(slope=fit[0],intercept=fit[1],inlier_fraction=(residual<2.5*sigma).mean(),
                     median_abs_aligned_mm=np.median(abs(pred[valid]-geometry[valid])),
                     correlation=np.corrcoef(x,y)[0,1])


def relocate(cam,vertices,residual,cap):
    xy=cam.project(vertices)
    d=sample(residual,xy)
    return cam.unproject(xy,cam.depth(vertices)+cap*np.tanh(d/cap))-vertices


def predict(view,folder):
    prepare_depth()
    rgb=view['rgb']
    h,w=rgb.shape[:2]
    np.save(DEPTH/'source.npy',rgb)
    img=cv.imread(str(folder/'matched.png'))
    np.save(DEPTH/'render.npy',cv.resize(img,(w,h),interpolation=cv.INTER_AREA)[:,:,::-1])
    py=os.getenv('PORTRAIT_TORCH_PYTHON','/usr/bin/python3')
    pref=os.getenv('PORTRAIT_DEVICE',read(REPORT/'environment.json')['render']['cycles'])
    attempts=[(py,pref),(py,'CPU'),(sys.executable,'CPU')]
    failed=[]
    for i,(interp,device) in enumerate(dict.fromkeys(attempts)):
        try:
            execute([interp,'-m','scripts.neural_depth',DEPTH,device],
                    DEPTH/f'torch_{i}.log','Relative depth '+device)
            return
        except (RuntimeError,OSError) as exc:
            failed.append(str(exc))
    raise RuntimeError('No supported torch + transformers interpreter: '+' | '.join(failed))


def build(view,folder):
    v,n,q,_=load_level(0,1)
    if (folder/'delta.npy').is_file():
        v+=np.load(folder/'delta.npy')
    cam=restore(CP/'03_relief')[0].cameras[0]
    tri=triangulate(q[:11144*4])
    zbuf,idx,bary=rasterize(cam.project(v),tri,cam.depth(v),cam.w,cam.h,True)
    normal=interpolate(n,tri,idx,bary)
    view_scale=view['row']['face_width_px']/710.
    ms=masks(view)
    valid=safe_skin(ms,view_scale)*(idx>=0)
    valid*=smooth((normal[:,:,2]-.37)/.38)
    # Prevent the depth model from treating frame outlines or invisible
    # anatomy as cheek and nasal depth. Compare one camera, equally scaled.
    valid*=1-inflate(ms['frame'],12*view_scale)
    valid*=1-inflate(ms['eyes'],10*view_scale)
    valid*=1-inflate(ms['lip'],6*view_scale)
    valid*=1-inflate(ms['nostrils'],7*view_scale)
    valid=blur(valid,3*view_scale)
    results=dict()
    depths=[]
    minimum_corr=1.
    for tag in ['source','render']:
        arr=np.load(DEPTH/(tag+'_disparity.npy'))
        aligned=[]
        scores=[]
        for data in arr:
            h,score=align(data,zbuf,valid)
            scores.append(score)
            aligned.append(h)
            minimum_corr=min(minimum_corr,score['correlation'])
        results[tag]=scores
        depths.append(np.stack(aligned))
    slope=depths[0]-depths[1]
    median=np.median(slope,axis=0)
    scatter=np.median(abs(slope-median),axis=0)*1.4826
    weight=valid/(1.+(scatter/2.5)**2)
    sign=(np.sign(depths[0]-np.minimum(zbuf,999))==np.sign(median))
    weight*=.25+.75*sign.mean(axis=0)
    weight*=smooth((abs(median)-.36)/1.3)
    field=blur(np.clip(median,-9.,9.)*weight,11*view_scale)/np.maximum(blur(weight,11*view_scale),.38)
    field*=blur(valid,15*view_scale)
    field*=SPEC['weight']
    if minimum_corr<SPEC['minimum_correlation']:
        field[:]=0
    np.save(DEPTH/'field.npy',field.astype('f'))
    vals=valid>.68
    for tag,depth in zip(['source','render'],depths):
        intensity=np.clip((399.-np.median(depth,axis=0))*2.25,0,255).astype('uint8')
        cv.imwrite(str(DEPTH/(tag+'_relative.png')),cv.applyColorMap(intensity,cv.COLORMAP_VIRIDIS))
    cv.imwrite(str(DEPTH/'disagreement.png'),cv.applyColorMap(np.clip(128+median*valid*13.,0,255).astype('uint8'),cv.COLORMAP_TWILIGHT_SHIFTED))
    results.update(parent=folder.name,dispersion=np.median(scatter[vals]),
                   median_abs_difference_mm=np.median(abs(median[vals])),
                   recommendation_rms_mm=np.sqrt((field[vals]**2).mean()),cap=SPEC['max_update_mm'],
                   compatible=minimum_corr>=SPEC['minimum_correlation'],
                   warning='Relative neural estimates aligned to the fitted scale. No second view and no measured physical accuracy.')
    write(DEPTH/'check.json',results)
    return results


def main(folder=None,cache=False):
    DEPTH.mkdir(exist_ok=True)
    view=selected()[0]
    folder=folder or CP/'feedback'/read(CP/'feedback/search.json')['best']
    try:
        if not SPEC.get('enabled',True):
            raise ValueError('Depth estimator disabled in configuration')
        if not cache:
            predict(view,folder)
        result=build(view,folder)
    except (ValueError,RuntimeError,OSError) as exc:
        result=dict(compatible=False,failure=str(exc),parent=folder.name,
            fallback='Continue with the fitted scan prior, image contours and shape-from-shading.')
        write(DEPTH/'check.json',result)
    print(result,flush=True)
    return result


if __name__=='__main__':
    main(cache='--reuse-network-output' in sys.argv)
