"""Register projected fibres at the camera pixel centres, then measure residual line coverage."""
import copy
from types import SimpleNamespace
import numpy as np
import cv2 as cv
from scipy.optimize import minimize
from .common import CP,ROOT,read,write,digest
from .strand_inverse import splat,support,quadrature
from .finesse import GuideFailure
from . import groom_fit
from .regions import blur,smooth
from .raster import sample

OPT=read(ROOT/'configs/centered-guides.json')


def centered_geometry(camera,offset):
    registered=copy.deepcopy(camera)
    registered.center=registered.center+np.asarray(offset)
    return registered


def select(records):
    old=records[0]['train']
    candidates=[r for r in records[1:] if r['safe']]
    def key(r):
        q=r['train']
        adverse=max(0.,q['luma_mae']/old['luma_mae']-1.013)
        return q['loss']/old['loss']+1.14*adverse
    if not candidates:
        raise GuideFailure('New alignment has no safely rooted controls')
    return min(candidates,key=key)['index']


def register(p,w,observations,mask,px):
    y,x=np.ogrid[:mask.shape[0],:mask.shape[1]]
    hold=(x//6+3*(y//5))%7==0
    use=mask>.46
    check=hold[use]
    if min(check.sum(),(~check).sum())<24:
        raise GuideFailure('No reliable incidence samples')
    def band(values):
        return (values-cv.GaussianBlur(values,(0,0),2.29*px))[use].astype('d')
    target=band(observations)
    def correlation(offset,gate):
        pred=band(splat(p+offset,w,*observations.shape))
        a,b=pred[gate],target[gate]
        a=a-a.mean()
        b=b-b.mean()
        return (a@b)/max(1.e-8,np.linalg.norm(a)*np.linalg.norm(b))
    def scores(delta):
        return dict(fit=correlation(delta,~check),check=correlation(delta,check))
    result=minimize(lambda value:-correlation(value,~check),[-.5,-.5],
        method='L-BFGS-B',bounds=[(-.996,-.012)]*2,options=dict(ftol=2.e-10))
    initial=scores([0.,0.])
    pixel=scores([-.5,-.5])
    fitted=scores(result.x)
    report=dict(initial=initial,analytic=pixel,fitted=fitted,displacement_px=result.x,
              count=int(use.sum()),verification=int(check.sum()))
    return result.x,report


def record(parent,folder,key,view,opt):
    from .runtime import blender
    y,x=np.nonzero(support(view,key)>.02)
    if len(x)<647:
        raise GuideFailure('No evidence for a line integral')
    px=view['row']['face_width_px']/710.
    keep=round(px*29)+14
    info=folder/'isolation.json'
    box=[int(x.min())-keep,int(y.min())-keep,int(x.max())+keep,int(y.max())+keep]
    data=dict(scene=digest(parent/'portrait.blend'),system=key,box=box,
              seed=opt['seed'],samples=opt['control_samples'],wh=list(view['rgb'].shape[1::-1]))
    if info.exists() and read(info)!=data:
        raise ValueError('Changed settings for paired hair isolation')
    write(info,data)
    status=folder/'occlusion.json'
    if not status.is_file():
        blender('occlusion-'+key,'probe_bare',folder,file=parent/'portrait.blend',log=folder/'bare.log')
    result=read(status)
    if result['request']!=digest(info) or any(digest(folder/k)!=v for k,v in result['files'].items()):
        raise ValueError('Occlusion data no longer consistent')
    return folder/('isolated_'+key+'.png')


def observe(parent,view,key,bare,trace):
    from .hair_density import geometry
    from .coverage import read_hair
    from .whisker import signals
    from .feedback import load_rgb
    cv.setNumThreads(6)
    cam,depth,_=geometry(parent)
    mask=support(view,key)
    px=view['row']['face_width_px']/710.
    p,r=read_hair(parent,key)
    gray=lambda z:cv.cvtColor(load_rgb(z,view['rgb'].shape[1::-1]),cv.COLOR_RGB2GRAY)
    y0,y1=map(gray,[bare,trace])
    y,x=np.nonzero(mask>.047)
    a,b=max(0,x.min()-22),max(0,y.min()-22)
    box=np.s_[b:y.max()+23,a:x.max()+23]
    xy=cam.project(p)
    z=cam.depth(p)
    visible=smooth((sample(depth,xy)-z+.147)/.226)*sample(mask,xy)
    ids=visible.max(1)>.08
    centers,mass,t=quadrature(xy[ids]-[a,b],r[ids]*2.*cam.f/z[ids],
                              visible[ids],33 if key!='scalp' else 22)
    goal=np.log((y0[box]+.042)/(y1[box]+.042))
    return register(centers,mass,goal,mask[box],px)


def align(parent,shift):
    from .generate_textures import load_level
    from .reconstruct_face import restore
    from .face_model import triangulate
    from .raster import rasterize,interpolate
    from .bake import recompute
    cam=centered_geometry(restore(CP/'03_relief')[0].cameras[0],shift)
    v,_,q,_=load_level(0,1)
    v+=np.load(parent/'delta.npy')
    tri=triangulate(q[:11144*4])
    z,index,bary=rasterize(cam.project(v),tri,cam.depth(v),cam.w,cam.h,True)
    return cam,z,interpolate(recompute(v,q),tri,index,bary)


def options(key,opt):
    settings=copy.deepcopy(groom_fit.OPT)
    for k in ['samples','probe_samples','seed']:
        settings[k]=opt[k]
    settings[key]['probes']=opt['rows'][key]
    return settings


def refine(parent,folder,cfg,view,key,opt=OPT):
    file=record(parent,folder,key,view,opt)
    check=folder/'phase.json'
    if not check.exists():
        shift,report=observe(parent,view,key,file,folder/'trace.png')
        write(check,report)
    report=read(check)
    shift=np.array(report['displacement_px'])
    if (report['fitted']['check']<report['initial']['check']+opt['min_gain'] or
        np.max(abs(shift+.5))>opt['max_center_adjustment']):
        raise GuideFailure('Pixel-center registration not confirmed on independent line samples')
    data=align(parent,shift)
    audit=groom_fit.fit(key,parent,folder,cfg,view,options(key,opt),data,opt['tuning'][key],select)
    audit.update(registration=report,sampling=opt['tuning'][key])
    return audit


def main():
    from .surface_pass import search
    for key,previous,state,name,views in [
        ('brows','alar','registered_brows','p96_brows','front eye bare_eye left45'),
        ('beard','registered_brows','registered_beard','p97_chin','front bare_face face right45'),
        ('scalp','registered_beard','registered','p98_roots','front bare_front left45 right90')]:
        def step(parent,folder,cfg,view,region=key):
            """Estimate subpixel registration of the projected density against a Cycles ablation pair. Reproject guides, fit coherent curvature and gauge, then screen cuticle scattering with the calibrated sensor. Independent sites test the registration and new shaft coverage."""
            return refine(parent,folder,cfg,view,region)
        search(SimpleNamespace(proposal=step,criterion=groom_fit.criterion),previous,state,name,views,errors=(GuideFailure,))


if __name__=='__main__':
    main()
