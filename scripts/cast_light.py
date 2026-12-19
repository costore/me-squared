"""Estimate a likely key-light direction using depth-separated occluder and receiver lines."""
import copy
import numpy as np
import cv2 as cv
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from .common import read,CP,ROOT,write
from .regions import curve,stroke,blur,linear,srgb,smooth,masks
from .generate_textures import load_level,png
from .face_model import triangulate
from .raster import rasterize,sample
from .reconstruct_face import restore
from .feedback import load_rgb


def source(az,el,center,radius):
    a,e=np.deg2rad([az,el])
    return center+radius*np.array([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)])


def fit_source(objects,shadows,center,radius):
    """Compare in the light's image plane rather than the selfie camera's plane."""
    width=np.array([len(p) for p in shadows],float)
    occluders=[]
    for points in objects:
        t=np.linspace(0.,1.,7,endpoint=False)[None,:,None]
        dense=(points[:-1,None,:]*(1.-t)+points[1:,None,:]*t)
        occluders.append(np.concatenate([dense.reshape(-1,3),points[-1:]]))
    def deviation(s):
        light=source(s[0],s[1],center,radius)
        def uv(pos):
            return (pos[:,:2]-light[:2])*(light[2]-116.)/(light[2]-pos[:,2,None])
        return np.concatenate([cKDTree(uv(rim)).query(uv(target),k=1)[0]*np.sqrt(14./size)
                        for rim,target,size in zip(occluders,shadows,width)])
    initial=[]
    for el in np.arange(4.,72.,3.):
        for az in np.arange(-54.,55.,4.):
            x=[az,el]
            initial.append((np.mean(np.log1p(deviation(x)**2)),x))
    result=None
    for _,start in sorted(initial)[:4]:
        solved=least_squares(deviation,start,bounds=([-59.,.1],[59.,76.]),loss='soft_l1',
                             f_scale=1.32,diff_step=.006,max_nfev=55)
        if result is None or solved.cost<result.cost:
            result=solved
    a,b=result.x
    return dict(azimuth=a,elevation=b,position=source(a,b,center,radius),
                rmse_mm=np.sqrt(np.mean(deviation([a,b])**2)),robust_cost=result.cost)


def redistribute(lamps,light,fraction):
    """Conserve total direct energy and its spectrum when moving part into a compact key."""
    work=copy.deepcopy(lamps)
    portion=0.
    spectrum=np.zeros(3,'d')
    for item in work:
        if item['position'] is None:
            continue
        energy=item['energy']*fraction
        portion+=energy
        item['energy']-=energy
        spectrum+=np.array(item['color'])*energy
    if portion<=1.e-8:
        raise ValueError('No direct source energy')
    work.append({**light,'energy':portion,'color':spectrum/portion})
    return work


def estimate(parent,view):
    rays=view['ann']['cast_shadow_bands']
    camera=restore(CP/'03_relief')[0].cameras[0]
    v,_,q,_=load_level(0,1)
    v+=np.load(parent/'delta.npy')
    z,_,_=rasterize(camera.project(v),triangulate(q[:11144*4]),camera.depth(v),camera.w,camera.h,True)
    bands=[]
    with np.load(parent/'optics.npz') as frame:
        outline=[frame['rims'][1],frame['bridge'],frame['rims'][0]]
    for record in rays[:3]:
        xy=curve(record['polyline'],19,False)
        bands.append(camera.unproject(xy,sample(z,xy)))
    target=np.array([0.,33.,66.])
    radius=820.
    results=[]
    for indices in ([0,1],[0,1,2],[0]):
        result=fit_source([outline[i] for i in indices],[bands[i] for i in indices],target,radius)
        x,h,f=result.pop('position')
        results.append(dict(**result,position=[.001*x,-.001*f,.001*h],target=[.0,-.066,.033],bands=indices))
    return results


def fit_radiance(matrix,target,weight,prior,penalty):
    from scipy.optimize import nnls
    mat=matrix.astype('d')
    y=target.astype('d')
    n,k=mat.shape
    certainty=np.sqrt(weight)
    norm=np.sqrt(penalty*np.sum(weight))
    estimate=prior.astype('d')
    for i in range(10):
        diff=mat@estimate-y
        importance=certainty/(1.+(abs(diff)/.031)**2)**.34
        design=np.vstack([mat*importance[:,None],norm*np.eye(k)])
        observed=np.r_[y*importance,norm*prior]
        estimate=nnls(design,observed,maxiter=120*k)[0]
    return estimate


def measure(parent,folder,view,cfg):
    from .runtime import blender
    directory=folder/'lamp_probes'
    directory.mkdir(exist_ok=True,parents=True)
    options=read(ROOT/'configs/restoration.json')['cast']
    estimates=estimate(parent,view)
    spec=copy.deepcopy(cfg['light']['calibrated'])
    for index,d in enumerate(spec):
        d['prior']=1.
        d['label']='original'
    for m in estimates:
        for size in options['sizes_m']:
            light=dict(**m,diameter=size,energy=options['probe_energy'],
                         color=[1.,.916,.825],prior=0.,label='frame')
            spec.append(light)
    if not (directory/'complete.json').is_file():
        write(directory/'sources.json',spec)
        blender('frame-scan','probe_occluder',directory,file=parent/'portrait.blend',log=folder/'lamp.log')
    return directory,read(directory/'complete.json'),estimates


def solve(directory,spec,view,cfg,settings):
    import os
    os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
    from .evaluate import sample_regions
    from .finish_skin import shading_field
    projection=[]
    gamma=cfg['camera']['gamma']
    exposure=cfg['camera']['exposure']
    # Solve at a coarser raster but retain enough resolution for the penumbra.
    for i,lamp in enumerate(spec):
        path=directory/f'{i:02d}.exr'
        im=cv.imread(str(path),-1)
        if im is None or not np.isfinite(im).all():
            raise ValueError('Invalid optical probe '+str(path))
        h,w=im.shape[:2]
        dims=w//2,h//2
        projection.append(cv.resize(im[:,:,::-1],dims,interpolation=cv.INTER_AREA))
    reference=linear((view['rgb'].astype('f')/255.)**gamma)/2.**exposure
    goal=cv.resize(reference,dims,interpolation=cv.INTER_AREA)
    ms=sample_regions(view)
    original=ms['skin']*1.+ms['forehead']*.20+ms['lips']*.44+ms['eyes']*.29+ms['beard']*.55
    original+=ms['brows']*.48+ms['hair']*.14
    weight=cv.resize(original.astype('f'),dims,interpolation=cv.INTER_AREA)
    sel=weight>.23
    cast=shading_field(view)
    penumbra=cv.resize(cast,dims,interpolation=cv.INTER_AREA)
    guard=blur((ms['glasses']|ms['eyes']).astype('f'),3.1)
    edge=(1.-cv.resize(guard,dims,interpolation=cv.INTER_AREA))
    priority=penumbra*smooth((edge-.3)/.65)
    mask=priority>.36
    weight+=priority*settings['region_gain']
    def samples(frame):
        lum=frame@np.array([.222,.695,.083],'f')
        band=lum-blur(lum,6.8)
        return np.r_[lum[sel][::2],band[mask],frame[sel][::7].ravel()]
    desired=samples(goal)
    design=np.stack([samples(layer) for layer in projection],1)
    metric=np.r_[weight[sel][::2],settings['bandpass_gain']*priority[mask],
                 settings['chroma_weight']*np.repeat(weight[sel][::7],3)]
    # Prior term penalizes moving too far away from the existing camera fit.
    prior=np.array([source['prior'] for source in spec])
    keep=np.arange(len(desired))%11!=2
    x=fit_radiance(design[keep],desired[keep],metric[keep],prior,settings['regularization'])
    def error(b):
        err=abs(design[~keep]@b-desired[~keep])
        return np.average(np.minimum(err,.16),weights=metric[~keep])
    lights=[]
    for i,gain in enumerate(x):
        item=copy.deepcopy(spec[i])
        item['energy']*=gain
        if item['energy']>.003:
            lights.append(item)
    check=dict(robust_error_previous=error(prior),robust_error_proposed=error(x),gains=x,
               pixel_constraints=int(len(desired)),check='Interleaved held-out pixels within the same observation.',
               active_sources=len(lights),emitter_power=[d['energy'] for d in lights if d['label']=='frame'])
    return lights,check


def proposal(parent,folder,cfg,view):
    """Recover the key from frame and shadow parallax. Refit its penumbra using individual Cycles irradiance probes."""
    options=read(ROOT/'configs/restoration.json')['cast']
    directory,spec,estimates=measure(parent,folder,view,cfg)
    lights,report=solve(directory,spec,view,cfg,options)
    cfg['light']['calibrated']=lights
    return dict(emitters=estimates,linear_fit=report,lamps=lights)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .finish_skin import shading_field
    view=selected()[0]
    area=shading_field(view)
    px=view['row']['face_width_px']/710.
    image=view['rgb'].astype('f')/255.
    exclude=masks(view)['frame']
    def err(d):
        frame=load_rgb(d/'matched.png',image.shape[1::-1])
        diff=cv.cvtColor(frame-image,cv.COLOR_RGB2GRAY)
        mask=area*(1.-exclude)
        return dict(luma_mae=np.average(abs(diff),weights=mask),
                    contrast_mae=np.average(abs(diff-blur(diff,18.3*px)),weights=mask))
    a,b=err(parent),err(folder)
    return b['contrast_mae']<a['contrast_mae'] and b['luma_mae']<=a['luma_mae']*1.05,dict(
                          previous=a,actual=b)
