"""Photo-guided groom, retaining native Curves for the editable asset."""
import cv2 as cv
import numpy as np
from scipy.interpolate import PchipInterpolator
from .common import CP,TEX,ROOT,CONFIG,read,write
from .regions import smooth,masks,blur,linear,srgb,inflate
from .generate_textures import load_level,png,pad
from .evaluate import sample_regions
from .feedback import load_rgb
from .groom import scatter,unit,strands,scalp_line
from .intrinsic import atlas_positions
from .raster import rasterize,interpolate,sample
from .reconstruct_face import restore
from .face_model import triangulate
from .correct_surface import attachment_offset

OPT=read(ROOT/'configs/polish.json')['strands']


def seam_line(prior):
    """Keep each temporal hairline monotonic as the curve turns away from camera."""
    angle=prior.x
    height=prior(angle)
    keep=np.ones(len(angle),bool)
    for sign in (-1,1):
        indices=np.where((angle*sign>38.)&(angle*sign<=69))[0][::sign]
        while len(indices)>=3:
            h=height[indices]
            gaps=np.diff(h)
            bad=np.where(gaps>0)[0]
            if not len(bad):
                break
            i=bad[0]
            a,b=indices[i],indices[i+1]
            # When two observations describe the same ray, keep the
            # smoother continuation of neighbouring angular samples.
            def cost(drop):
                seq=indices[indices!=drop]
                slopes=np.diff(height[seq])/np.diff(angle[seq])
                return np.linalg.norm(np.diff(slopes))+.04*np.linalg.norm(slopes)
            remove=min((a,b),key=cost)
            keep[remove]=False
            indices=indices[indices!=remove]
    return PchipInterpolator(angle[keep],height[keep])


def detect_axis(gray,radius):
    a=cv.Sobel(gray,cv.CV_32F,1,0)
    b=cv.Sobel(gray,cv.CV_32F,0,1)
    x=blur(a*a-b*b,radius)
    y=blur(2*a*b,radius)
    angle=.5*np.arctan2(y,x)+np.pi/2
    direction=np.stack([np.cos(angle),np.sin(angle)],2)
    confidence=np.hypot(x,y)/(blur(a*a+b*b,radius)+.0025)
    return direction,confidence


def pigment_gain(reference,rendered):
    v=np.percentile(reference,12.)
    u=np.percentile(rendered,12.)
    return float(np.clip(((v+6.)/(u+6.))**2,.10,1.25))


def eyebrows(view,cam,depth,normals,rng):
    """Trace brow hair around observed mid-shafts instead of extruding a solid band."""
    regions=masks(view)
    gray=cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY).astype('f')/255.
    width=view['row']['face_width_px']/710.
    axis,conf=detect_axis(gray,2.43*width)
    dark=np.clip((blur(gray,2*width)-gray)/(.17+gray),.0,1.)
    detail=blur(dark,.58*width)
    permitted=blur(inflate(regions['brow'],7*width),3.0*width)*(1.-regions['frame'])
    density=(detail**1.42+.0017)*(.15+.85*conf)*permitted
    density[depth>5000]=0.
    midpoint=view['pts'][168,0]
    y,x=np.ogrid[:len(gray),:gray.shape[1]]
    groups=[]
    for sign in (-1.,1.):
        wt=density*(sign*(x-midpoint)>0)
        wt[wt<.00005]=0
        if wt.sum()<=0:
            raise ValueError('No valid eyebrow ridge')
        n=round(OPT['brow_per_side']*1.32)
        choice=rng.choice(wt.size,n,replace=True,p=(wt/wt.sum()).ravel())
        uy,ux=np.divmod(choice,gray.shape[1])
        centers=np.c_[ux,uy]+rng.uniform(-.55,.55,(n,2))
        u=(abs(centers[:,0]-midpoint)/width-68)/219.
        inner=1.-smooth(u/.29)
        outer=smooth((u-.57)/.41)
        natural=unit(np.c_[sign*(1.-.64*inner),-.39-1.50*inner+1.50*outer])
        oriented=sample(axis,centers)
        oriented=np.where((oriented*natural).sum(1,keepdims=True)<0,-oriented,oriented)
        mix=.73*sample(conf,centers)[:,None]
        initial=unit(natural*(1.-mix)+oriented*mix+rng.normal(0,.079,(n,2)))
        length=width*np.clip(rng.lognormal(np.log(32.),.32,n),12.,58.)
        length*=1.-.26*outer
        # Coherent curvature without forcing the two sides to match.
        t=np.linspace(0.,1.,9)[None,:,None]
        dv=np.c_[-initial[:,1],initial[:,0]]*sign
        arch=np.clip(rng.normal(.49,.26,n),-.16,1.33)
        direction=initial[:,None,:]*(t-.5)+dv[:,None,:]*arch[:,None,None]*(t-.5)**2
        screen=centers[:,None,:]+length[:,None,None]*direction
        lift=rng.uniform(.22,.84,n)[:,None,None]*np.sin(t*2.74)+.18*t-.052
        z=sample(depth,screen)
        surf=cam.unproject(screen,z)
        nrm=unit(sample(normals,screen))
        hair=surf+lift*nrm
        dist=np.linalg.norm(np.diff(hair,axis=1),axis=-1)
        good=(dist.max(1)<2.6)&(dist.sum(1)<12)&(dist.sum(1)>1.8)&(z.max(1)<5000)
        radius=OPT['brow_radius_mm']*rng.uniform(.69,1.17,n)[:,None]*(1.-.86*t[:,:,0]**1.9)
        groups.append((hair[good][:OPT['brow_per_side']],radius[good][:OPT['brow_per_side']]))
    return groups


def crop(v,n,tri,line,rng):
    def delta(p):
        return p[:,1]-line(np.rad2deg(np.arctan2(p[:,0],p[:,2])))
    subset=tri[delta(v[tri].mean(1))>-14.]
    p,normal=scatter(v,n,subset,int(3.2*OPT['scalp']),rng)
    x,y,z=p.T
    phase=.7*np.sin(.61*x+.11*y)+.5*np.cos(1.6*x-.23*y)+.40*np.sin(z*.92)
    margin=delta(p)+phase
    prob=smooth((margin+3.)/8.8)*smooth((90.-abs(x))/6.)
    prob*=1.-.29*smooth((z-48)/26.)*smooth((y-72.)/20.)
    ids=np.flatnonzero(rng.uniform(size=len(p))<prob)
    keep=rng.choice(ids,min(len(ids),OPT['scalp']),replace=False)
    p=p[keep]
    normal=normal[keep]
    margin=margin[keep]
    x,y,z=p.T
    # Sweep from the forehead to the vertex, then towards the nape.
    front=smooth((z-31.)/41.)
    side=smooth((abs(x)-46.)/33.)
    roll=smooth((y-60.)/53.)
    flow=np.c_[-.29+.006*x+.14*np.sin(z*.132),-.82+front*(1.92-.73*side)+.55*roll,
               -.76-.27*roll+.07*np.sin(x*.31)]
    tangent=unit(flow-normal*(normal*flow).sum(1,keepdims=True))
    direction=unit(normal+tangent*(.47+.23*front+.32*side)[:,None])
    length=OPT['buzz_mm']*rng.uniform(.81,1.13,len(p))*(.69+.31*roll)
    length*=.63+.37*smooth((margin+1.)/7.)
    return strands(p,normal,direction,length,OPT['scalp_radius_mm'],rng,
                   points=5,bend=tangent*.11,scatter_angle=.128,tip=.81,depth=.064)


def jaw(v,n,tri,rng):
    x,y,z=v[tri].mean(1).T
    valid=(abs(x)>45)&(z>19)&(z<90)&(y<22)&(y>-81)
    pts,nrm=scatter(v,n,tri[valid],OPT['jaw_stubble']*3,rng)
    x,y,z=pts.T
    valid=np.flatnonzero(rng.uniform(size=len(pts))<(.18+.72*smooth((-y-8)/34)+.3*smooth((y-12)/10)))
    take=valid[:OPT['jaw_stubble']]
    p=pts[take]; normals=nrm[take]
    flow=np.c_[np.zeros(len(p)),np.full(len(p),-1.),np.full(len(p),-.41)]
    tangent=unit(flow-normals*(flow*normals).sum(1,keepdims=True))
    direction=unit(tangent+.93*normals)
    length=rng.uniform(.54,2.25,len(p))
    return strands(p,normals,direction,length,.027,rng,points=4,tip=.54,scatter_angle=.24)


def scalp_tone(folder,prior,line):
    valid,pos=atlas_positions()
    x,y,z=pos.T
    alpha=np.rad2deg(np.arctan2(x,z))
    prior_w=smooth((y-prior(alpha).astype('f')+3.)/11.)
    revised=smooth((y-line(alpha).astype('f')+3.)/11.)
    tone=load_rgb(folder/'albedo.png')
    rgb=linear(tone[valid])
    dense=1.-.88*smooth((z-24.)/42.)*smooth((y-75.)/33.)
    relative=(prior_w-revised)*dense*read(ROOT/'configs/polish.json')['occlusion']['darker_scalp']
    rgb*=np.exp(relative[:,None]*np.array([1.13,.93,.74],'f'))
    # Measured exposed scalp is cooler and lighter than the sun-exposed brow.
    front=smooth((z-36)/34.)*smooth((y-86)/22.)
    rgb*=1.+(revised*front)[:,None]*np.array([.19,.44,.65],'f')
    tone[valid]=srgb(rgb)
    png(folder/'albedo.png',pad(tone,valid,23))


def proposal(parent,folder,cfg,view):
    """Reconstruct individual brow paths from local image tensors. Fit anatomical hairline, stubble and reflection."""
    rng=np.random.default_rng(CONFIG['seed']+33)
    cam=restore(CP/'03_relief')[0].cameras[0]
    v,n,q,_=load_level(0)
    tri=triangulate(q[:11144*16])
    depth,ids,bary=rasterize(cam.project(v),tri,cam.depth(v),cam.w,cam.h,True)
    nrm=interpolate(n,tri,ids,bary)
    prior=scalp_line(view,cam,depth)
    line=seam_line(prior)
    groups=dict(scalp=[crop(v,n,tri,line,rng)],brows=eyebrows(view,cam,depth,nrm,rng))
    base=CP/'07_groom'
    for name in ('lashes','vellus','beard'):
        path=base/(name+'.npz')
        if not path.exists():
            continue
        with np.load(path) as data:
            p=data['positions']
            radii=data['radii']
        if name=='beard':
            chin=p[:,0,1]<-55.
            keep=rng.uniform(size=len(p))<np.where(chin,.65,.49)
            p=p[keep];radii=radii[keep]
            factor=np.where(p[:,0,1]<-55.,1.46,1.21)
            p=p[:,:1]+(p-p[:,:1])*factor[:,None,None]
        groups[name]=[(p,radii)]
    if 'beard' in groups:
        groups['beard'].append(jaw(v,n,tri,rng))
    newdir=folder/'strands'
    newdir.mkdir(exist_ok=True)
    cage=load_level(0,1)[0]
    offsets=np.load(folder/'delta.npy')
    bindings=dict(np.load(folder/'bindings.npz'))
    meta={}
    for key,items in groups.items():
        pos=np.concatenate([item[0] for item in items]).astype('f')
        radii=np.concatenate([item[1] for item in items]).astype('f')
        assert np.isfinite(pos).all() and radii.min()>0.
        bindings[key]=attachment_offset(pos[:,0],cage,offsets).astype('f')
        np.savez(newdir/(key+'.npz'),positions=pos,radii=radii)
        meta[key]=dict(count=len(pos),mean_radius_mm=np.mean(radii[:,0]),
                       length_mm=np.linalg.norm(np.diff(pos,axis=1),axis=2).sum(1).mean())
    np.savez(folder/'bindings.npz',**bindings)
    write(newdir/'groom.json',meta)
    cfg['hair_variant']=str(newdir.relative_to(CP))
    masks0=sample_regions(view)
    gray=cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY)
    src=cv.imread(str(parent/'matched.png'),0)
    dst=cv.resize(src,gray.shape[1::-1],interpolation=cv.INTER_AREA)
    gains={}
    for name,part in [('scalp','hair'),('brows','brows'),('beard','beard')]:
        mask=masks0[part]
        if mask.any():
            gains[name]=np.clip(pigment_gain(gray[mask],dst[mask]),OPT['specular_min'],.75)
    gains['lashes']=.27
    cfg['groom'].update(model=OPT['model'],specular=gains,
         scalp_radius=1.09,scalp_length=1.,scalp_brightness=.65,
         brows_radius=1.,brows_length=1.,brows_brightness=.71,beard_radius=.78,
         beard_brightness=.75,lashes_radius=1.06,vellus_radius=.89)
    scalp_tone(folder,prior,line)
    result=dict(objects=meta,calibrated_reflectance=gains,source='Ridge orientation and confidence from the source photo')
    write(folder/'fibres.json',result)
    return result


def criterion(parent,folder,before,after):
    def error(stats):
        return np.mean([abs(np.log(max(.01,m['contrast_render'])/max(.01,m['contrast_photo'])))
                        for key,m in stats['regions'].items() if key in ('brows','hair','beard') and m])
    a,b=error(before),error(after)
    return b<a,dict(contrast_error_before=a,contrast_error_after=b)
