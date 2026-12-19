"""Suppress projected hardware, image borders and lighting in the editable UV maps.

Work in log reflectance relative to the measured skin median. Excluded regions
are extended from their atlas neighbours. Colour from posterior skin and the
scalp transitions is marked as procedural and never promoted to evidence.
"""
import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt
from .common import CP,ROOT,REPORT,CONFIG,TEX,read,write
from .face_model import triangulate
from .generate_textures import (RAW,atlas_lookup,load_level,png,noise3,pad,SIZE,
                                _gutter,ear_zone)
from .raster import sample,rasterize,interpolate
from .regions import srgb,linear,blur,smooth,masks,inflate
from .feedback import load_rgb
from .groom import scalp_line
from .reconstruct_face import restore


def diffuse_fill(values,trust,radii):
    """Normalised convolution on valid neighbours, progressive extension."""
    a=values if values.ndim==3 else values[:,:,None]
    original=trust[:,:,None]
    out=np.zeros_like(a)
    remain=np.ones_like(original)
    for radius in radii:
        w=blur(original,radius)
        local=blur(a*original,radius)/np.maximum(w,1.e-4)
        conf=smooth((w-.06)/.51)
        out+=remain*conf*local
        remain*=1-conf
    return (a*original+out*(1-original)).reshape(values.shape)


def surface_support(pos):
    x,y,z=pos.T
    return smooth((z-24.)/29.)*smooth((y+85.)/16.)*smooth((79.-abs(x))/9.)


def atlas_positions():
    # Same topology and loop order as the photo projection.
    valid=np.load(RAW/'valid.npy')
    cache=RAW/'surface_position.npy'
    if cache.exists():
        pos=np.load(cache,mmap_mode='r')
    else:
        v,n,q,uv=load_level(0)
        which,bary=atlas_lookup(q,uv)
        if np.any((which>=0)!=valid):
            raise ValueError('Different atlas version')
        pos=interpolate(v,triangulate(q),which,bary)[valid]
        np.save(cache,pos)
    return valid,pos


def atlas_image(valid,field):
    arr=np.zeros((*valid.shape,*field.shape[1:]),'f')
    arr[valid]=field
    return arr


def uv_blur(data,valid,sigma):
    m=valid.astype('f')
    w=blur(m,sigma)
    value=blur(data,sigma)
    return value/np.maximum(.09,w if value.ndim==2 else w[:,:,None])


def gray(path):
    return cv.imread(str(path),0).astype('f')/255.


def frame_falloff(frame,scale):
    dist=cv.distanceTransform((frame<.10).astype('uint8'),cv.DIST_L2,5)
    return smooth((dist-7*scale)/(12*scale))


def scalp_weight(view,camera,pos):
    v,n,q,_=load_level(0)
    z,_,_=rasterize(camera.project(v),triangulate(q[:11144*16]),
                    camera.depth(v),camera.w,camera.h,True)
    line=scalp_line(view,camera,z)
    x,y,d=pos.T
    w=np.empty(len(pos),'f')
    for offset in range(0,len(x),1500000):
        sl=slice(offset,offset+1500000)
        theta=np.rad2deg(np.arctan2(x[sl],d[sl]))
        w[sl]=smooth((y[sl]-line(theta)+3.)/11.)
    return w


def diagnostic(albedo,valid,exterior,neck,base,frame,alar):
    rgb=albedo[valid]
    xyz=np.log(np.maximum(linear(rgb),.003)/base)
    y=cv.cvtColor(albedo.astype('f'),cv.COLOR_RGB2GRAY)
    # Gradient percentile in edge bands, excluding ordinary gland texture.
    scale=SIZE/4096
    lum=blur(y,1.3*scale)
    grad=np.hypot(*np.gradient(lum))[valid]
    def metric(ms):
        return float(np.percentile(grad[ms],98)*255) if ms.any() else None
    return dict(frame_gradient_p98=metric((frame>.01)&exterior),alar_gradient_p98=metric(alar>.20),
                neck_colour_log_p99=float(np.percentile(abs(xyz[neck]),99)) if neck.any() else None,
                skin_log_range=np.percentile(xyz[exterior],[2,98],axis=0))


def overlay(data,value,w):
    return data*(1.-w[:,None])+value*w[:,None]


def exterior_mask(valid):
    cache=RAW/'exterior.npy'
    if not cache.is_file():
        _,_,q,uv=load_level(0)
        which,bary=atlas_lookup(q,uv)
        np.save(cache,(which[valid]%len(q))<11144*16)
    return np.load(cache)


def rebuild(folder,view,opt):
    cv.setNumThreads(8)
    repair=opt.get('deghost',False)
    valid,pos=atlas_positions()
    ext=exterior_mask(valid)
    x,y,z=pos.T
    ax=abs(x)
    support=surface_support(pos)
    ear=ear_zone(pos)
    neck=(y<-71)&(z<46)&ext
    cam=restore(CP/'03_relief')[0].cameras[0]
    scalp=scalp_weight(view,cam,pos)
    ms=masks(view)
    px=view['row']['face_width_px']/710
    scale=SIZE/4096
    base=np.array(read(REPORT/'skin.json')['median_linear_rgb'],'f')
    baseline=load_rgb(TEX/'base_color.png')
    if not (folder/'albedo.png').exists():
        previous=baseline
    else:
        previous=load_rgb(folder/'albedo.png')
    raw=linear(.16*baseline[valid]+.84*previous[valid])
    log_rgb=np.log(np.maximum(.003,raw)/base)
    with np.load(RAW/'projection.npz') as projection:
        xy=projection['xy']
        vis=projection['visibility']
    frame=sample(ms['frame'],xy)*vis
    face_clear=sample(frame_falloff(ms['frame'],px*opt['frame_padding']),xy)
    eyelids=sample(blur(inflate(ms['eyes'],5*px),2.4*px),xy)
    brow=sample(blur(ms['brow'],5*px),xy)*support
    nostril=sample(blur(inflate(ms['nostrils'],6*px),4*px),xy)*support
    lip=gray(TEX/'lip.png')[valid]
    nose=smooth((27-ax)/8)*smooth((y+14)/8)*smooth((29-y)/12)*smooth((z-86)/11)
    eyelid=np.exp(-((ax-31)/16)**2-((y-33)/8)**2)*smooth((z-60)/20)
    cheek=np.exp(-((ax-39)/23)**2-((y-6)/22)**2)*smooth((z-42)/20)
    beard=smooth((-y-7.)/11.)*smooth((y+81.)/15.)*smooth((37.-ax)/13.)*smooth((z-65)/22)*(1.-lip)
    brow*=np.exp(-((y-53)/10)**2)*smooth((z-55)/23.)
    lower=smooth((-y-10.)/24.)
    nasals=nose*smooth((ax-10)/5)*smooth((9-y)/6)*smooth((y+13)/6)
    alar=nasals*(1.-smooth((vis-.45)/.42))
    print('Surface regions',flush=True)
    initial=diagnostic(previous,valid,ext,neck,base,frame,alar)
    # Large normal variation at the external nasal contour makes division by
    # the diffuse calibration unstable. Propagate shading-free colours across
    # this neighbourhood, keeping measured wrinkles where reliable.
    observed=smooth((vis-.22)/.66)*support*face_clear*(1.-eyelids)*(1.-nostril*.92)
    observed*=1.-nasals*(1.-smooth((vis-.64)/.32))
    observed*=1.-scalp
    structure=gray(TEX/'observation.png')[valid]
    obs=observed*(1.-brow*.91)
    # Exclude saturated glints, preserve small asymmetric colour variation.
    if repair:
        obs*=1.-occlusion_border(pos)
        # The original frame casts a secondary curved shadow on the zygoma.
        # Reject it as evidence of pigment even when the lens is absent.
        lower_arc=ms['frame'].copy()
        lower_arc[:int(view['pts'][168,1]+25*px)]=0.
        shadow=np.zeros_like(lower_arc)
        for offset in [21,33,46,58]:
            shadow=np.maximum(shadow,np.roll(lower_arc,int(offset*px),axis=0))
        shadow=blur(inflate(shadow,5*px),7*px)
        obs*=1.-sample(shadow,xy)*.86
        obs*=1.-smooth((y-65)/35)*smooth((ax-43.)/18.)*smooth((74.-z)/18.)
        obs*=1.-smooth((abs(x)-54.)/18.)*.5
        obs*=1.-smooth((y-99.)/13.)*.8
        obs*=1.-chin_mask(y,ax)*.9
    cap=np.clip(log_rgb,-1.58,.85)
    level=atlas_image(valid,cap)
    trust=atlas_image(valid,obs)
    if repair:
        coarsened=harmonic_fill(level,trust)
        filled=level*trust[:,:,None]+coarsened*(1.-trust[:,:,None])
        del coarsened
    else:
        filled=diffuse_fill(level,trust,[6*scale,16*scale,36*scale,77*scale,135*scale])
    filled[~valid]=0
    small=uv_blur(filled,valid,5.8*scale)[valid]
    broad=uv_blur(filled,valid,57.*scale)[valid]
    detail=filled[valid]-small
    mid=small-broad
    del level,filled,trust
    print('Decomposed intrinsic reflectance',flush=True)
    # Separate residual diffuse lighting from stable chromatic structure.
    # The weights remain higher over naturally dark tissue and vermilion.
    mean=broad.mean(axis=1)
    chin=beard*smooth((-y-47.)/11.)
    low_weight=np.clip(opt['exposure_keep']+.23*lip+.13*eyelid+.14*beard-.16*nasals-.08*cheek,.21,.97)
    low=np.clip(mean,-1.2,.51)*low_weight
    chroma=(broad-mean[:,None])*opt['colour_keep']
    out=low[:,None]+chroma+mid*opt['middle_keep']
    out+=detail*(opt['detail_keep']*(1.-brow*.84)*(1.-beard*.32))[:,None]
    # Keep the outer lip crease pigmented even when it turns away from the camera.
    fold=smooth((23.-ax)/5.)*smooth((y+33.)/4.)*smooth((-y-20.)/4.)
    fold*=smooth((z-(96.-.008*ax*ax))/5.)*(1.-smooth((z-(110.-.020*ax*ax))/3.))
    fold*=1-smooth(vis/.85)
    # Low-frequency tone extends across gaps, without dark borders on UV islands.
    extended=blur(atlas_image(valid,obs),40*scale)[valid]
    reliable=np.maximum(extended,obs)
    include=smooth((reliable-.016)/.35)*support
    if repair:
        # Fade to the common skin prior across the side of the head, with
        # no abrupt silhouette-shaped cut even on relit profile views.
        include=surface_support(pos)*smooth((z-27.)/59.)*smooth((y+87.)/23.)
        include*=smooth((125.-y)/24.)
        include*=1.-.50*smooth((ax-47.)/23.)
        include*=1.-.78*scalp
    tint=1.-.075*lower
    tint*=1.-.09*ear
    shade=out*include[:,None]+np.log(tint)[:,None]*(1.-include[:,None])
    shade-=ear[:,None]*np.array([-.025,.23,.20],'f')
    if not repair:
        shade-=alar[:,None]*np.array([.20,.35,.38],'f')
    shade-=eyelid[:,None]*np.array([.05,.11,.14],'f')
    shade-=beard[:,None]*np.array([.079,.092,.090],'f')
    shade-=brow[:,None]*opt['brow_pigment']
    # Faint, cool shaved roots under separate three-dimensional strands.
    dense=scalp*(1.-.88*smooth((z-24.)/42.)*smooth((y-75.)/33.))
    shade-=dense[:,None]*opt['darker_scalp']*np.array([1.13,.93,.74],'f')
    shade+=scalp[:,None]*np.array([.060,.088,.12],'f')
    colour=base*np.exp(np.clip(shade,-2.33,1.04))
    # Warm mucosa and nostril walls. Preserve the original lip chromaticity.
    colour=overlay(colour,np.array([.109,.029,.020],'f'),nostril*.82)
    colour=overlay(colour,np.array([.105,.019,.021],'f'),fold)
    colour=overlay(colour,np.array([.265,.08,.066],'f'),lip*.24)
    if repair:
        rim=occlusion_border(pos)
        crease=smooth((ax-12.)/5.)*smooth((24.-ax)/3.)*smooth((108.-z)/4.)
        tissue=base*(np.array([.95,.89,.88],'f')-.23*crease[:,None])
        colour=overlay(colour,tissue,.60*rim)
        # Preserve measured lower-lip pigmentation up to the line of contact.
        lo=np.exp(-((y+29.)/4.)**2)*smooth((23.-ax)/6.)*smooth((z-97.)/7.)
        colour=overlay(colour,np.array([.224,.054,.060],'f'),lo*.44)
    colour[~ext]=[.118,.023,.020]
    # Continuous surface detail in mm. Never copy clothing, ear-edge
    # background or mirrored skin to compensate for missing observations.
    print('Generating continuous dermal variation',flush=True)
    pigmentation=noise3(pos,5.42,618)
    grain=noise3(pos,.86,536)
    speck=noise3(pos,.22,342)
    var=(1.-obs*.80)*ext
    colour*=1.+((pigmentation*.061+grain*.064+speck*.085)*var)[:,None]
    colour[:,0]*=1.+pigmentation*var*.03
    colour[:,2]*=1.-pigmentation*var*.026
    colour=srgb(np.clip(colour,.002,.82))
    corrected=atlas_image(valid,colour)
    gutter=_gutter(valid,24)
    png(folder/'albedo.png',pad(corrected,valid,indices=gutter))
    final=diagnostic(corrected,valid,ext,neck,base,frame,alar)
    print('Albedo quality',initial,final,flush=True)
    for key in ['roughness','subsurface','specular']:
        source=gray(TEX/(key+'.png'))[valid]
        lipzone=np.maximum(blur(atlas_image(valid,lip),7*scale)[valid],fold)
        if key=='roughness':
            extra=opt['lip_roughness']+.025*grain+.041*speck
            source=source*(1.-lipzone)+lipzone*extra
            source+=.039*nose+.016*cheek+.045*eyelid
        elif key=='specular':
            source=source*(1.-lipzone)+lipzone*opt['lip_specular']
            source*=1.-.14*nose-.12*beard-.11*eyelid
        if key=='subsurface':
            source*=1.+.11*cheek+.24*ear
        png(folder/(key+'.png'),pad(atlas_image(valid,source),valid,indices=gutter))
    png(folder/'trusted.png',atlas_image(valid,obs*structure))
    return dict(before=initial,after=final,usable_exterior_fraction=float((obs[ext]*structure[ext]>.50).mean()),
                exclusions=['eyewear','eye openings','hair','neck and clothing','self-occlusion','grazing nose contours'])


def proposal(parent,folder,cfg,view):
    """Re-estimate intrinsic colour for new lighting, remove frame residue and neck contamination, control wetness by tissue."""
    opt=read(ROOT/'configs/polish.json')['intrinsic']
    cfg['material'].update(opt['material'])
    report=rebuild(folder,view,opt)
    write(folder/'intrinsic.json',report)
    return dict(report=report,settings=opt)


def criterion(parent,folder,before,after):
    a=read(folder/'intrinsic.json')
    metrics={key: a['after'][key]/max(a['before'][key],1.e-5)
             for key in ['frame_gradient_p98','alar_gradient_p98','neck_colour_log_p99']
             if a['before'][key] is not None}
    return sum(v<1. for v in metrics.values())>=2,metrics


def occlusion_border(pos):
    x,y,z=pos.T
    return (smooth((abs(x)-12.)/5.)*smooth((26.-abs(x))/4.)*
            smooth((y+13.)/4.)*smooth((19.-y)/9.)*
            smooth((z-89.)/8.)*smooth((109.-z)/4.))


def harmonic_fill(data,confidence):
    """Approximate Dirichlet extension across excluded pixels with a multigrid solve."""
    source=data if data.ndim==3 else data[:,:,None]
    shape=source.shape
    trust=confidence[:,:,None]
    levels=[(source,trust)]
    a,w=source,trust
    while min(a.shape[:2])>60:
        sz=((a.shape[1]+1)//2,(a.shape[0]+1)//2)
        weighted=cv.pyrDown(a*w,dstsize=sz).reshape(sz[1],sz[0],shape[2])
        w=cv.pyrDown(w,dstsize=sz).reshape(sz[1],sz[0],1)
        a=weighted/np.maximum(w,.0001)
        levels.append((a,w))
    state=np.zeros_like(a)
    for k,(a,w) in enumerate(reversed(levels)):
        if k:
            state=cv.resize(state,a.shape[1::-1],interpolation=cv.INTER_LINEAR).reshape(a.shape)
        trust=smooth(w/.50)
        for _ in range(28 if not k else max(3,11-k*2)):
            state=a*trust+cv.blur(state,(3,3)).reshape(a.shape)*(1.-trust)
    return state.reshape(data.shape)


def chin_mask(y,ax):
    return smooth((-y-61.)/14.)*smooth((51.-ax)/22.)


def cleaned(parent,folder,cfg,view):
    """Refit nasal wing depth edges, reject pixels projected behind them, and harmonically extend skin under occlusions."""
    from .correct_surface import alar_profile,attachments
    from .bake import check_normals
    v,n,q,_=load_level(0,1)
    current=v+np.load(folder/'delta.npy')
    camera=restore(CP/'03_relief')[0].cameras[0]
    nasal={}
    if 'alar' in view['ann']:
        new,nasal=alar_profile(current,q,camera,view)
        if not check_normals(v,new,q):
            np.save(folder/'delta.npy',new-v)
            attachments(folder,v,new-v)
        else:
            nasal['rejected_for_normals']=True
    opt=read(ROOT/'configs/polish.json')['occlusion']
    cfg['material'].update(opt['material'])
    report=rebuild(folder,view,opt)
    report['nasal_edge']=nasal
    write(folder/'intrinsic.json',report)
    return dict(report=report,settings=opt)
