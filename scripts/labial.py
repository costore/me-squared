"""Fit the inner vermilion by measuring the spectral trough at the closed lips."""
import numpy as np
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/labial.json')
BASE=CP/'30_labial'


def basis(pts,line,opt=OPT):
    """Three overlapping tissue zones in mm, following the sagittal gap survey."""
    from .regions import smooth
    from scipy.ndimage import gaussian_filter1d
    x,y,z=pts.T
    u,v,t=line.T
    sigma=max(1.,.181/np.median(np.diff(u)))
    seam=np.interp(x,u,gaussian_filter1d(v,sigma))
    front=np.interp(x,u,gaussian_filter1d(t,2.*sigma))
    depth=z-front
    active=smooth((24.7-abs(x))/4.31)*smooth((depth+3.62)/2.33)*smooth((opt['max_depth_mm']-depth)/1.43)
    dy=y-seam
    weight=np.exp(-((dy[:,None]-[.003,.632,-.732])/opt['mask_radii_mm'])**2)
    return active[:,None]*weight*(np.abs(dy[:,None])<3.7)


def gain(mask,values,opt=OPT):
    params=np.asarray(opt['controls'])
    a=np.zeros((3,5))
    np.add.at(a,params[:,0].astype(int),params[:,1:-1]*np.asarray(values)[:,None])
    return np.clip(1.+mask@a,*opt['gain_limits'])


def apply(maps,mask,values,opt=OPT):
    from .regions import srgb,linear
    factors=gain(mask,values,opt)
    return dict(albedo=srgb(np.clip(linear(maps['albedo'])*factors[:,:3],0.,1.)),
           subsurface=np.clip(maps['subsurface']*factors[:,3],0.,1.),
           roughness=np.clip(maps['roughness']*factors[:,4],.174,.86))


def optimize(response,target,weight,bounds,penalty):
    from scipy.optimize import lsq_linear
    A=response.reshape(-1,response.shape[-1])
    y=target.ravel()
    w=np.repeat(np.sqrt(weight),response.shape[1])
    m=np.linalg.norm(w[:,None]*A,axis=0)
    scale=penalty*np.maximum(m,m.max()*.42)**2+1.e-9
    params=np.zeros(A.shape[1])
    for _ in range(6):
        confidence=w/np.sqrt(np.hypot(1.,(A@params-y)/.049))
        mat=np.vstack([confidence[:,None]*A,np.diag(np.sqrt(scale))])
        sol=lsq_linear(mat,np.r_[confidence*y,np.zeros(A.shape[1])],bounds=(-bounds,bounds),tol=1.e-9)
        params=sol.x
    return params


def zoom_coords(coords,box,factor):
    p=coords-np.array(box[:2])
    if np.any((p<0.)|(p>=np.subtract(box[2:],box[:2]))):
        raise ValueError('Profiles are outside the optical crop')
    return (p+.5)*factor-.5


def section_mask(high,folder,opt):
    from .correct_surface import lip_section
    from .surface_atlas import chart
    from .generate_textures import png,pad,_gutter
    from .common import CONFIG
    v=np.load(high/'portrait_sculpt.npy')
    with np.load(high/'registered.npz') as data:
        q,uv,n=[data[k] for k in ('q','uv','n')]
    line=lip_section(v,n,q,level=CONFIG['sculpt']['levels'],res=42)
    xyz=np.stack([line[k] for k in ('x','y','z')],axis=1)
    if len(xyz)<38.*42 or np.min(line['gap'])<0.:
        raise ValueError('Unsupported internal lip surface')
    size=CONFIG['textures']['size']
    valid=np.load(CP/'05_skin/valid.npy')
    x,y,z=v.T
    selected=(abs(x)<26.)&(y>-36.)&(y<-18.)&(z>92.)
    a,b,p=chart(v,q,uv,selected,size)
    localized=basis(p,xyz,opt)
    full=np.zeros((size,size,3),'f')
    full[a,b]=localized
    png(folder/'labial.png',pad(full,valid,indices=_gutter(valid,24)),16)
    np.savez_compressed(folder/'profile.npz',xyz=xyz,gap=line['gap'])
    return dict(samples=len(xyz),min_gap_mm=line['gap'].min(),coverage=np.sum(localized>.05,axis=0),
                mask=digest(folder/'labial.png'))


def frame(view,opt):
    from .lip_contour import minimum,contour
    from .transport import LUMA
    x,y=contour(view)
    f=view['row']['face_width_px']/710.
    offset,confidence=minimum((view['rgb'].astype('f')/255.)@LUMA,x,y,f)
    y+=offset
    box=[int(np.floor(x.min()-22*f)),int(np.floor(y.min()-34*f)),
         int(np.ceil(x.max()+22*f)),int(np.ceil(y.max()+33*f))]
    return box,x,y,confidence,f


def capture(parent,folder,view,opt=OPT):
    from .runtime import blender
    import cv2 as cv
    cv.setNumThreads(6)
    folder.mkdir(exist_ok=True,parents=True)
    base=CP/read(parent/'params.json')['material']['bake_dir']
    if read(base/'topology.json')['delta_sha']!=digest(parent/'delta.npy'):
        raise ValueError('Stale labial surface')
    planned=dict(sha=digest(parent/'portrait.blend'),options=opt,dimensions=list(view['rgb'].shape[1::-1]),
                 crop=frame(view,opt)[0],sculpt=digest(base/'portrait_sculpt.npy'))
    path=folder/'input.json'
    if not path.exists():
        summary=section_mask(base,folder,opt)
        write(folder/'section.json',summary)
        write(path,planned)
    if (read(path)!=planned or read(folder/'section.json')['mask']!=digest(folder/'labial.png')):
        raise ValueError('Inconsistent lip geometry')
    done=folder/'finished.json'
    if not done.is_file() or read(done)['request']!=digest(path):
        blender('Labial transport','probe_labial',folder,file=parent/'portrait.blend',log=folder/'gains.log')
    if read(done)['samples']!=[digest(folder/('%02d.png'%i)) for i in range(len(opt['controls'])+1)]:
        raise ValueError('Incomplete labial measurements')
    return planned


def profiles(view,opt=OPT):
    import cv2 as cv
    from .raster import sample
    from .regions import smooth
    box,x,y,confidence,f=frame(view,opt)
    offsets=np.linspace(-8.5,8.5,35)
    loc=np.stack(np.broadcast_arrays(x[:,None],y[:,None]+f*offsets),-1)
    src=sample(view['rgb'].astype('f')/255.,loc,cv.INTER_CUBIC)
    accept=smooth((confidence-opt['min_trust'])/.45)
    weight=accept[:,None]*(.088+.912*np.exp(-((offsets+.42)/3.77)**2))
    held=(np.arange(len(x))//round(opt['measurement_stride']*f))%4==1
    return loc,offsets,src,weight,held


def scores(reference,image,weight,held,offsets):
    diff=abs(reference-image)
    cost=diff.mean(2)
    def average(w):
        return np.average(cost,weights=weight*w[:,None])
    inside=abs(offsets)<=1.68
    use=weight[:,inside]
    def channel(a):
        return np.einsum('ijk,ij->k',a[:,inside],use)*255./use.sum()
    return dict(train=average(~held),held=average(held),all=np.average(cost,weights=weight),
           target=channel(reference),render=channel(image),core_rgb_mae=channel(diff))


def calibrate(folder,view,opt=OPT):
    import cv2 as cv
    from .feedback import load_rgb
    from .raster import sample
    from scipy.ndimage import gaussian_filter
    settings=read(folder/'input.json')
    loc,off,src,weight,held=profiles(view,opt)
    point=zoom_coords(loc,settings['crop'],opt['zoom'])
    images=[]
    for k in range(len(opt['controls'])+1):
        crop=load_rgb(folder/('%02d.png'%k))
        if not np.array_equal(crop.shape[1::-1],np.diff(np.reshape(settings['crop'],(2,2)),axis=0)[0]*opt['zoom']):
            raise ValueError('Uncalibrated lip crop')
        filtered=cv.GaussianBlur(crop,(0,0),.438*opt['zoom'])
        images.append(sample(filtered,point,cv.INTER_CUBIC))
    baseline=images[0]
    response=np.stack([z-baseline for z in images[1:]],axis=-1)
    # Average derivative in the direction along the inner fold to suppress path noise.
    jac=gaussian_filter(response,(4.51,.63,0.,0.))
    active=(weight>.012)&(~held[:,None])
    params=optimize(jac[active],(src-baseline)[active],weight[active],
                     np.asarray(opt['controls'])[:,-1],opt['tikhonov'])
    start=scores(src,baseline,weight,held,off)
    proposals=[]
    for scale in [.49,.72,.91,1.]:
        estimate=baseline+np.einsum('ijkl,l->ijk',jac,params*scale)
        proposals.append(dict(amount=scale,scores=scores(src,estimate,weight,held,off)))
    trial=min(proposals,key=lambda d:d['scores']['train'])
    update=params*trial['amount']
    summary=dict(pre=start,tests=proposals,selected=trial,coefficients=update,held_gain=
        1.-trial['scores']['held']/start['held'],profiles=len(held),held=int(held.sum()),
        explanation='Exposure derivatives filtered along the measured arc, applied to three overlapping zones on the sculpt in real mm. No geometry displacement.')
    np.savez_compressed(folder/'readings.npz',target=src,probes=images,weights=weight,held=held,parameters=update)
    write(folder/'response.json',summary)
    return summary


class LowSignal(ValueError):
    pass


def proposal(parent,folder,cfg,view):
    """Calibrate reflectance and scatter in the opposed vermilion, with sagittal contact measured on the sculpt. Preserve the existing lip gap. Fit a spectral cross-section and check held-out strips on a fresh exposure."""
    from .surface_atlas import process
    import cv2 as cv
    cv.setNumThreads(5)
    capture(parent,BASE,view)
    rec=calibrate(BASE,view)
    if rec['held_gain']<OPT['min_effect']:
        raise LowSignal('No reliable reduction of error at the labial fold')
    base=CP/cfg['material']['bake_dir']
    line=np.load(BASE/'profile.npz')['xyz']
    def use(v):
        x,y,z=v.T
        return (abs(x)<26.)&(y>-36.)&(y<-18.)&(z>92.)
    def color(p,fields):
        return apply(fields,basis(p,line),rec['coefficients'])
    audit=process(parent,folder,base,use,color,keys=('albedo','subsurface','roughness'))
    cfg['quality']=OPT['samples']
    return dict(calibration=rec,coverage=read(BASE/'section.json'),texture=audit,options=OPT)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    import cv2 as cv
    from .feedback import load_rgb
    from .raster import sample
    view=selected()[0]
    loc,off,src,weight,held=profiles(view)
    results=[]
    for p in (parent,folder):
        img=load_rgb(p/'matched.png',view['rgb'].shape[1::-1])
        measure=sample(img,loc,cv.INTER_CUBIC)
        results.append(scores(src,measure,weight,held,off))
    a,b=results
    color=[m['regions']['lips']['delta_e76'] for m in [before,after]]
    rgb=[m['regions']['lips']['mae_rgb'] for m in [before,after]]
    ok=(b['held']<a['held'] and b['all']<a['all'] and b['core_rgb_mae'][0]<a['core_rgb_mae'][0]
        and color[1]<color[0]+OPT['max_color_degradation'] and rgb[1]<rgb[0]+OPT['rgb_tolerance'])
    return ok,dict(profiles=results,lip_delta_e=color,lip_rgb=rgb,held_gain=1.-b['held']/a['held'])


if __name__=='__main__':
    import sys
    from .surface_pass import search
    search(sys.modules[__name__],'whisker_response','labial','p122_labial','face front bare_face left45',
           errors=(LowSignal,))
