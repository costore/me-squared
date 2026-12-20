"""Photographic skin reflectance, confidence-aware multi-view projection and relief."""
import math
import gc
import cv2 as cv
import numpy as np
from numba import njit
from .common import CP, TEX, REPORT, CONFIG, write, read
from .analyze_photos import selected
from .camera import Camera
from .face_model import triangulate,loop_triangles
from .raster import rasterize,interpolate,sample
from .regions import smooth,blur,linear,srgb,inflate,masks,safe_skin,stroke
from .optimize_geometry import height_from_shading
from .bake import vertex_height,recompute,bake,bounded_detail,check_normals

SURF=CP/'04_surface'
RAW=CP/'05_skin'
T=CONFIG['textures']
SIZE=T['size']


def png(path,values,bits=8):
    scale=65535 if bits==16 else 255
    a=np.rint(np.clip(values,0,1)*scale).astype(np.uint16 if bits==16 else np.uint8)
    if a.ndim==3 and a.shape[-1]==3:
        a=a[:,:,::-1]
    if not cv.imwrite(str(path),a,[cv.IMWRITE_PNG_COMPRESSION,2]):
        raise IOError(path)


@njit(cache=True)
def _gutter(valid,radius):
    h,w=valid.shape
    ys,xs=np.where(valid)
    # Multi-source flood, retaining a stable index for repeated map padding.
    idx=np.full((h,w),-1,np.int32)
    q=np.empty(h*w,np.int32)
    end=len(ys)
    for i in range(end):
        j=ys[i]*w+xs[i]
        idx[ys[i],xs[i]]=j
        q[i]=j
    start=0
    for step in range(radius):
        stop=end
        for i in range(start,stop):
            y=q[i]//w
            x=q[i]%w
            for j,k in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if j>=0 and j<h and k>=0 and k<w and idx[j,k]<0:
                    idx[j,k]=idx[y,x]
                    q[end]=j*w+k
                    end+=1
        start=stop
    return q[len(ys):end].copy(),idx.ravel()[q[len(ys):end]]


def pad(source,valid,radius=16,indices=None):
    a=source.copy()
    dst,src=_gutter(valid,radius) if indices is None else indices
    flat=a.reshape(-1,*source.shape[2:])
    flat[dst]=flat[src]
    return a


@njit(cache=True,inline='always')
def _hash(x,y,z,seed):
    k=(x*73856093)^(y*19349663)^(z*83492791)^(seed*1597334677)
    k=((k^(k>>16))*0x7feb352d)&0xffffffff
    k=((k^(k>>15))*0x846ca68b)&0xffffffff
    return ((k^(k>>16))&0xffffff)/8388608.-1.


@njit(cache=True,inline='always')
def _noise(x,y,z,seed):
    a,b,c=math.floor(x),math.floor(y),math.floor(z)
    u=x-a; v=y-b; w=z-c
    u=u*u*(3-2*u); v=v*v*(3-2*v); w=w*w*(3-2*w)
    p=(_hash(a,b,c,seed)*(1-u)+_hash(a+1,b,c,seed)*u)*(1-v)
    p+=(_hash(a,b+1,c,seed)*(1-u)+_hash(a+1,b+1,c,seed)*u)*v
    q=(_hash(a,b,c+1,seed)*(1-u)+_hash(a+1,b,c+1,seed)*u)*(1-v)
    q+=(_hash(a,b+1,c+1,seed)*(1-u)+_hash(a+1,b+1,c+1,seed)*u)*v
    return p*(1-w)+q*w


@njit(cache=True)
def noise3(p,length,seed):
    result=np.empty(len(p),np.float32)
    for i in range(len(p)):
        result[i]=_noise(p[i,0]/length,p[i,1]/length,p[i,2]/length,seed)
    return result


def repair(img,mask,scale):
    """Normalized extension from valid neighbours with a feathered boundary."""
    hole=inflate(mask,4.5*scale)
    valid=(1.-hole)[:,:,None]
    radius=13.*scale
    coarse=blur(img*valid,radius)/np.maximum(.018,blur(valid,radius))
    edge=blur(inflate(hole,6*scale),4*scale)[:,:,None]
    return img*(1-edge)+coarse*edge


def reflectance(view,illumination,idx):
    rgb=view['rgb'].astype('f')/255.
    masks0=masks(view)
    scale=view['row']['face_width_px']/710.
    face=safe_skin(masks0,scale)
    ref=linear(illumination)
    lum=np.mean(ref,2)
    # Eyeglass frames, pads and specular edges stay off the albedo and relief.
    frame=inflate(masks0['frame'],1.4*scale)
    exclude=np.maximum(frame,masks0['eyes'])
    exclude=inflate(exclude,1*scale)
    restore=cv.inpaint(view['rgb'],(exclude>.1).astype('uint8'),max(3,7*scale),cv.INPAINT_NS).astype('f')/255.
    edge=blur(inflate(exclude,1.1*scale),.9*scale)[:,:,None]
    clean=rgb*(1-edge)+restore*edge
    valid=(face>.87)&(lum>.14)&(lum<.64)
    if valid.sum()<256:
        valid=(face>.3)
    if valid.sum()<16:
        raise ValueError('Too little unoccluded skin for colour extraction')
    base=np.median(linear(clean[valid])*.22/(ref[valid]+.004),axis=0)
    base=np.clip(base,.028,.72)
    # Inverse diffuse ratio with a soft floor to avoid dividing by cast shadows.
    predicted=(ref+.010)/.23
    total=np.log((linear(clean)+.005)/(base*predicted+.005))
    scale_l=blur(total,11*scale)
    high=total-blur(total,2.25*scale)
    mid=total-scale_l-high
    lip=masks0['lip']
    brow=masks0['brow']
    scalp=blur(masks0['scalp'],12*scale)
    # Reduce residual illumination and suppress chromaticity of clipped highlights.
    eyelid=blur(inflate(masks0['eyes'],14*scale),10*scale)
    dist=np.mean(scale_l,axis=2,keepdims=True)
    tint=scale_l-dist
    blend=(.86+.14*lip-.26*eyelid)[:,:,None]
    wide=tint*blend+np.clip(dist,-1.18,.56)*(.54+.24*lip+.12*eyelid)[:,:,None]
    shade=wide+mid*.73+high*.85
    shade*=1-.72*scalp[:,:,None]
    shade*=1-.48*brow[:,:,None]
    # Color near the eyelid edge is based on surrounding tissue, never iris pixels.
    eye=blur(masks0['eyes'],2*scale)[:,:,None]
    shade=shade*(1-eye)+np.array([-.62,-.94,-1.02],np.float32)*eye
    dermis=np.clip(base*np.exp(shade),base*.12,np.minimum(.85,base*2.05))
    dermis=dermis*(1-.28*scalp[:,:,None])
    # Do not divide by the nearly black lip contact line or nostril interiors.
    if 'lip_seam' in view['ann']:
        seam=blur(stroke(frame.shape,view['ann']['lip_seam'],8*scale),3*scale)[:,:,None]
        dermis=dermis*(1-seam)+seam*np.array([.082,.016,.017],np.float32)
    holes=blur(inflate(masks0['nostrils'],4*scale),3*scale)[:,:,None]
    dermis=dermis*(1-holes)+holes*np.array([.142,.047,.027],np.float32)
    dermis=repair(dermis,frame,scale)
    # Band-limited intrinsic shape from shading. Do not engrave frames or facial hair.
    y,x=np.ogrid[:rgb.shape[0],:rgb.shape[1]]
    pts=view['pts']
    beard_zone=smooth((y-pts[2,1])/(28*scale))*smooth((218*scale-np.abs(x-pts[2,0]))/(50*scale))
    ok=(1-inflate(np.maximum.reduce([masks0['eyes'],frame,masks0['nostrils']]),3*scale))
    ok*=masks0['skin']*(1-brow)*(1-scalp)*(1-.77*(1-lip)*beard_zone)
    ok=blur(ok,2*scale)
    gray=np.log(.58*clean[:,:,0]+.34*clean[:,:,1]+.08*clean[:,:,2]+.055)
    signal=(blur(gray,.55*scale)-blur(gray,7.5*scale))*ok
    estimated=height_from_shading(np.clip(signal*1.4,-.17,.17),.18,.95,lam=.34,screen=.108/scale)
    # units in mm, face width prior only converts the image-domain slope
    measured=np.clip((estimated-blur(estimated,9*scale))/(5.45*scale),-.13,.13)
    measured+=np.clip((gray-blur(gray,1.1*scale))*ok,-.1,.1)*.14
    measured*=ok*T['detail_strength']
    confidence=(1.-.97*frame)*(1.-masks0['eyes'])*(1.-.95*scalp)*(1.-.60*brow)
    png(RAW/f'projected_albedo_{idx}.png',srgb(dermis))
    png(RAW/f'photo_detail_{idx}.png',.5+measured/.24,16)
    png(RAW/f'frame_exclusion_{idx}.png',frame)
    return (dermis.astype('f'),base.astype('f'),measured.astype('f'),
            masks0,confidence.astype('f'))


def load_level(i,level=2):
    with np.load(SURF/f'view{i}_level{level}.npz') as d:
        return d['v'],d['n'],d['q'],d['uv']


def atlas_lookup(q,uv):
    tri=loop_triangles(q)
    pix=uv.reshape(-1,2)*[SIZE,-SIZE]+[-.5,SIZE-.5]
    _,which,bary=rasterize(pix,tri,np.ones(len(pix)),SIZE,SIZE)
    return which,bary


def visibility(cam,view,pos,nrm,v,q):
    # Occlusion test in camera space, independent of UV back-face weighting.
    xy=cam.project(v)
    depth,_,_=rasterize(xy,triangulate(q[:11144*16]),cam.depth(v),cam.w,cam.h,True)
    edge=blur(np.isin(view['seg'],[1,3,5]).astype('f'),7*view['row']['face_width_px']/710)
    screen=cam.project(pos).astype('f')
    z=cam.depth(pos).astype('f')
    front=(cam.origin.astype('f')-pos)
    cos=np.sum(front*nrm,axis=1)/np.maximum(1.e-8,np.linalg.norm(front,axis=1))
    occlusion=smooth((1.6-abs(sample(depth,screen)-z))/1.25)
    weight=smooth((cos-.085)/.48)*occlusion
    weight*=smooth((sample(edge,screen)-.21)/.69)
    inside=np.logical_and(screen>=0.,screen<[cam.w-1,cam.h-1]).all(1)
    weight*=inside
    return screen,weight.astype('f')


def ear_zone(pos):
    x,y,z=pos.T
    return (smooth((abs(x)-65.)/17.)*smooth((y+32)/20)*smooth((46-y)/20)*
            smooth((38-z)/25)*smooth((z+35)/17))


def project(data,models):
    """Accumulate projected colour and detail on the same registered surface."""
    base_v,base_n,q,uv=load_level(0)
    which,bary=atlas_lookup(q,uv)
    tri=triangulate(q)
    valid=which>=0
    yy,xx=np.nonzero(valid)
    ids=which[valid] % len(q)
    # The first 11,144 quads contain exterior skin and ears. Do not sample
    # facial albedo through an opening onto the inner mouth or the orbits.
    exterior=ids<11144*16
    count=len(ids)
    print('UV texels',count,flush=True)
    attrs=np.zeros((count,8),np.float32)
    total=np.zeros(count,np.float32)
    defaults=[]
    for i,(view,cam) in enumerate(zip(data,models)):
        if i:
            v,n,q2,_=load_level(i)
            assert np.array_equal(q,q2)
        else:
            v=base_v
            n=base_n
        pos=interpolate(v,tri,which,bary)[valid]
        norm=interpolate(n,tri,which,bary)[valid]
        illum=cv.imread(str(SURF/f'illumination_{i}.png'),-1)[:,:,::-1].astype('f')/65535.
        colors,base,detail,ms,conf=reflectance(view,illum,i)
        del illum
        screen,weight=visibility(cam,view,pos,norm,v,q)
        weight*=exterior
        defaults.append(base)
        # Only use the mask as evidence of measured colour. Repaired albedo
        # still contributes a continuous estimate under a frame.
        frame=sample(ms['frame'],screen)
        evidence=sample(conf,screen)
        lip=sample(ms['lip'],screen)
        scalp=sample(ms['scalp'],screen)
        if i==0:
            surface=pos
            np.savez(RAW/'projection.npz',uv_y=yy.astype('i'),uv_x=xx.astype('i'),
                     xy=screen,visibility=weight,confidence=evidence)
        importance=weight**2*max(.08,view['row']['texture_score'])*(.13+.87*evidence)
        total+=importance
        attrs[:,:3]+=sample(colors,screen)*importance[:,None]
        attrs[:,3]+=sample(detail,screen)*importance
        attrs[:,4]+=lip*importance
        attrs[:,5]+=evidence*importance
        attrs[:,6]+=scalp*importance
        attrs[:,7]+=frame*importance
        if i==0:
            reach=weight.copy()
        else:
            reach=np.maximum(reach,weight)
        print('Projection',i,'RGB linear reference',base,'texels',np.count_nonzero(weight>.2),flush=True)
        del pos,norm,weight,screen,frame,evidence,lip,scalp
    attrs/=np.maximum(total,1.e-8)[:,None]
    return valid,surface,reach,attrs,np.median(defaults,axis=0),exterior,ear_zone(surface)


def regions_and_relief(pos,reach,attrs,base,exterior,ear):
    """Assign tissue-dependent appearance and procedural subpixel estimates in mm."""
    x,y,z=pos.T
    def gauss(x0,y0,w,h):
        return np.exp(-((abs(x)-x0)/w)**2-((y-y0)/h)**2)
    front=smooth((z-45)/38)
    jaw=smooth((-y-8)/44)
    forehead=gauss(0,78,45,37)*front
    cheek=gauss(40,6,18,21)*front
    nose=gauss(0,13,15,31)*front
    oil=np.clip(.66*forehead+nose,0.,1.)
    eyes=gauss(31,32,21,11)*front
    lip=attrs[:,4]*reach
    # Scalp continuation on the unobserved back and temples.
    scalp=smooth((y-26-64*smooth((z+35)/70))/9)*(1-smooth((z-38)/22))
    scalp=np.maximum(scalp,attrs[:,6]*reach)
    # Low-frequency variation is anchored in 3D, including on both sides of seams.
    grain=noise3(pos,1.5,8)
    flush=noise3(pos,6.,75)
    fine=noise3(pos,.215,452)
    freckle=noise3(pos,.42,646)
    blotch=smooth((freckle-.45)/.50)*smooth((grain+.4)/.83)
    prior=base[None,:]*(1+.073*flush+.04*grain-.20*scalp-.092*jaw)[:,None]
    prior[:,1]*=1-.14*ear
    prior[:,2]*=1-.08*ear
    # Let the neck inherit a little beard shadow rather than a clipped shirt.
    blend=reach*(1-.59*scalp)*(1-.48*ear)
    color=prior*(1-blend[:,None])+attrs[:,:3]*blend[:,None]
    color[~exterior]=[.126,.026,.022]
    pore_zone=(1.+.43*nose+.24*cheek-.20*eyes-.49*lip)
    supplement=1.-reach*attrs[:,5]
    # Break up the smooth falloff on occluded areas as well as the front.
    color*=np.maximum(.5,1.+fine*(.032+.055*supplement)+grain*.025-
                       blotch*(.064+.11*supplement))[:,None]
    tint=flush*.025+grain*.014
    color[:,0]*=1+tint
    color[:,2]*=1-tint*1.45
    rough=np.clip(.505-.10*oil-.135*lip-.048*eyes+.036*jaw+.033*grain+.049*fine,.26,.67)
    spec=np.clip(.308+.055*oil+.078*lip+.035*eyes-.012*grain,.20,.56)
    sss=np.clip(.25+.08*cheek+.13*ear+.057*lip-.09*scalp-.04*jaw,.095,.5)
    # Pore depression with a low, positive shoulder. Three-dimensional field
    # remains continuous across UV borders and keeps an independent synthetic mask.
    pit=smooth((fine-.16)/.68)
    shoulder=np.exp(-((fine-.19)/.12)**2)
    simulated=(.004*shoulder-.023*pit+.0035*grain+.0035*freckle)*pore_zone*T['pore_strength']
    lip_lines=noise3(pos*np.array([1.,.13,.3],'f'),.23,344)
    simulated+=lip*.016*lip_lines
    simulated*=exterior
    measured=attrs[:,3]*reach
    # The micro-normal carries a separate, finer band only.
    micro=(noise3(pos,.085,912)*.006+noise3(pos,.143,84)*.004)*pore_zone
    micro*=T['pore_strength']*exterior
    return dict(base_color=srgb(color),roughness=rough,specular=spec,subsurface=sss,
                measured=measured,synthetic=simulated,micro=micro,lip=lip,
                observation=reach*attrs[:,5],visibility=reach,frame=reach*attrs[:,7])


def generate():
    cv.setNumThreads(8)
    RAW.mkdir(exist_ok=True)
    cams=[Camera.from_dict(d) for d in read(CP/'03_relief/fit.json')['cameras']]
    current=selected()
    valid,pos,reach,attrs,base,exterior,ear=project(current,cams)
    np.save(RAW/'valid.npy',valid)
    gutter=_gutter(valid,24)
    layers=regions_and_relief(pos,reach,attrs,base,exterior,ear)
    del pos,attrs,ear,reach
    gc.collect()
    def image(a):
        canvas=np.zeros((*valid.shape,*a.shape[1:]),np.float32)
        canvas[valid]=a
        return pad(canvas,valid,indices=gutter)
    for label in ['base_color','roughness','specular','subsurface','observation','visibility','lip','frame']:
        png(TEX/f'{label}.png',image(layers[label]))
    high_obs=layers['observation']>.65
    H=T['displacement_mm']
    photo=image(layers['measured'])
    proc=image(layers['synthetic'])
    micro=image(layers['micro'])
    png(TEX/'relief_photo.png',.5+photo/(2*H),16)
    png(TEX/'relief_procedural.png',.5+proc/(2*H),16)
    # Convert the simulated-only high band to a tangent normal, attenuated at seams.
    gy,gx=np.gradient(micro)
    tangent=np.stack([-gx/.076,gy/.076,np.ones_like(micro)],axis=2)
    tangent/=np.linalg.norm(tangent,axis=2,keepdims=True)
    png(TEX/'micro_normal.png',.5+.5*tangent)
    stats=dict(size=SIZE,median_linear_rgb=base,uv_valid_texels=int(valid.sum()),
               photo_evidence_fraction=float(high_obs[exterior].mean()),
               photo_rms_mm=np.sqrt(np.mean(layers['measured'][high_obs]**2)) if high_obs.any() else None,
               procedural_rms_mm=np.sqrt(np.mean(layers['synthetic']**2)),
               photo_max_mm=abs(layers['measured']).max(),synthetic_max_mm=abs(layers['synthetic']).max())
    del current,exterior,layers,gx,gy,micro,tangent
    gc.collect()
    print('Surface field',stats,flush=True)
    field=photo+proc
    del photo,proc
    level=CONFIG['sculpt']['levels']
    v,n,q,uv=load_level(0,level)
    h=vertex_height(q,uv,field)
    h=bounded_detail(v,n,q,np.clip(h,-H,H))
    displaced=v+n*h[:,None]
    np.save(SURF/'sculpt_mm.npy',displaced)
    before=recompute(v,q)
    after=recompute(displaced,q)
    # UV triangle interpolation of the *actual* signed difference.
    signed=np.sum((displaced-v)*n,axis=1)
    normal,delta,ok=bake(v,before,after,q,uv,signed,SIZE)
    normdot=np.sum(before*after,axis=1)
    stats.update(triangle_reversals=check_normals(v,displaced,q),high_quads=len(q),z_rms_mm=np.sqrt(np.mean(signed**2)),
                 vertex_cosine_p01=np.percentile(normdot,1),
                 backfacing_after_detail=int(np.count_nonzero(normdot<0)),
                 bake_coverage_on_low_uv=float(ok[valid].mean()),
                 bake_peak_mm=float(np.max(abs(delta))),displacement_midlevel=.5,
                 full_range_m=2*H*.001)
    del field,v,n,q,uv,after,before,displaced
    gc.collect()
    dilate=_gutter(ok,24)
    normal[~ok]=[0,0,1]
    png(TEX/'normal.png',.5+.5*pad(normal,ok,indices=dilate),16)
    png(TEX/'displacement.png',.5+pad(delta,ok,indices=dilate)/(2*H),16)
    print('Bake',stats,flush=True)
    write(REPORT/'skin.json',stats)
    if stats['triangle_reversals'] or stats['backfacing_after_detail'] or stats['bake_coverage_on_low_uv']<.995 or not np.isfinite(h).all():
        raise ValueError('UV baking validation failed')


if __name__=='__main__':
    generate()
