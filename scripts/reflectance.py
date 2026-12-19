"""Fit intrinsic colour at multiple scales. Corneal highlights and shadows never enter the atlas."""
import numpy as np
import cv2 as cv
from .common import CP,TEX,ROOT,REPORT,read,write
from .feedback import load_rgb,WORK
from .face_model import loop_triangles,triangulate
from .generate_textures import SIZE,RAW,png,load_level,pad,noise3
from .regions import linear,srgb,smooth,blur,stroke,masks,inflate,safe_skin
from .raster import sample,rasterize,interpolate
from .reconstruct_face import restore
from .intrinsic import diffuse_fill,atlas_positions,exterior_mask,atlas_image,gray
from .intrinsic_light import low_band,TARGET
from .finish_skin import shading_field
from .evaluate import sample_regions
from .mesh_audit import match_seams,seam_statistics


def render_uv(v,q,uv,cam,texture):
    """Project the material input without any lighting or appearance shader."""
    z,ii,bary=rasterize(cam.project(v),triangulate(q),cam.depth(v),cam.w,cam.h,True)
    coord=interpolate(uv.reshape(-1,2),loop_triangles(q),ii,bary)
    pixels=coord*[texture.shape[1],-texture.shape[0]]+[-.5,texture.shape[0]-.5]
    projected=sample(texture,pixels)
    projected[ii<0]=0.
    return projected,ii>=0


def reprojection(folder,save=False):
    pose=restore(CP/'03_relief')[0].cameras[0]
    v,_,q,uv=load_level(0,1)
    v+=np.load(folder/'delta.npy')
    im,ok=render_uv(v,q[:11144*4],uv[:11144*4],pose,load_rgb(folder/'albedo.png'))
    if save:
        png(folder/'projected_pigment.png',im,16)
    return im,ok


def recover(photo,albedo,weight,support,px):
    """Retain fine measured variation. Only use the neural prediction for broad colour."""
    skin=weight>.58
    if np.count_nonzero(skin)<250:
        raise ValueError('Insufficient area to calibrate albedo')
    center=np.median(albedo[skin],axis=0)
    ratios=np.log((albedo+.009)/(center+.009))
    ratios=np.clip(ratios,-.62,.46)
    shade=ratios.mean(axis=2)
    chroma=ratios-shade[:,:,None]
    # Mask hardware before any filter that might spread it to adjacent texels.
    log_a=.80*shade[:,:,None]+.88*chroma
    extended=diffuse_fill(log_a,weight,[3.8*px,12.*px,30.*px,60.*px])
    coarse=blur(extended,2.64*px)
    y=cv.cvtColor(photo,cv.COLOR_RGB2GRAY)
    y=np.log(y+.025)
    def normalized(field,s):
        kernel=blur(support,s*px)
        return blur(field*support,s*px)/np.maximum(.0001,kernel)
    contrast=np.clip(normalized(y,.41)-normalized(y,2.51),-.29,.247)
    # Retain pigmentation between the high and low bands, with limited
    # contrast in order to suppress residual cast shadows.
    middle=np.clip(normalized(y,2.51)-normalized(y,8.9),-.29,.205)
    return coarse,((1.03*contrast+.53*middle)*support).astype('f')


if __name__=='__main__':
    import sys
    reprojection(WORK/sys.argv[1],True)


def protected(view):
    """Confidently projected accessories, glints and their remote shadows."""
    out=shading_field(view)
    for item in view['ann'].get('nose_cast_edges',[]):
        out=np.maximum(out,blur(stroke(out.shape,item['path'],item['width']),item['feather']))
    return smooth((out-.013)/.63)


def prepare(view,folder):
    x0,y0,x1,y1=read(TARGET/'inputs.json')['rect']
    area=np.s_[y0:y1,x0:x1]
    px=view['row']['face_width_px']/710.
    rgb=linear(view['rgb'].astype('f')/255.)[area]
    layers=masks(view)
    trust=safe_skin(layers,px)[area]
    m={k:v[area] for k,v in layers.items()}
    reject=protected(view)[area]
    exclude=np.maximum.reduce([m[key] for key in ('frame','eyes','scalp','nostrils','lip','brow')])
    # Raw image contrast is guarded more strictly than the low band, especially under the rim.
    support=(1.-blur(inflate(exclude,3.45*px),3.15*px))*m['skin']*(1.-reject)
    beard=sample_regions(view)['beard'][area].astype('f')
    support*=1.-.48*blur(beard,6.*px)
    with np.load(TARGET/'observed.npz') as data:
        confidence,reflection,albedo=(data[k] for k in ('confidence','residual','albedo'))
    weight=np.minimum(trust,confidence)*(1.-inflate(exclude,4.*px))*(1.-.24*reject)
    offset,high=recover(rgb,albedo,weight,support,px)
    # Specular residual is not a measurement of oiliness. Use its local deviation
    # with a low gain, relative to the same setting estimated on the rendering.
    with np.load(TARGET/'rendered.npz') as prediction:
        rel=np.log((reflection.mean(2)+.014)/(prediction['residual'].mean(2)+.014))
    gloss=low_band(np.clip(rel,-.75,.75),weight,7.6*px)
    gloss-=np.median(gloss[weight>.62])
    gloss=np.clip(gloss,-.6,.6)
    png(folder/'intrinsic_contrast.png',.5+high,16)
    png(folder/'intrinsic_support.png',support,16)
    png(folder/'intrinsic_broad.png',.5+offset,16)
    png(folder/'gloss_residual.png',.5+gloss*.7,16)
    return np.dstack([offset,high,weight,gloss]).astype('f'),[x0,y0]


def leakage(im,valid,view):
    """Diagnostic dependence of UV pigmentation on inferred illumination in camera space."""
    x0,y0,x1,y1=read(TARGET/'inputs.json')['rect']
    area=np.s_[y0:y1,x0:x1]
    with np.load(TARGET/'observed.npz') as intr:
        valid=valid[area]&(intr['confidence']>.53)
        shading=np.log(intr['shading'].mean(2)+.024)
        ref=np.log(intr['albedo'].mean(2)+.014)
    lum=np.log(linear(im[area]).mean(2)+.012)
    err=lum-ref
    err-=np.median(err[valid])
    shading-=np.median(shading[valid])
    error,light,density=err[valid],shading[valid],lum[valid]
    band=low_band(err,valid.astype('f'),10.4)[valid]
    def score(k):
        return np.corrcoef(k,light)[0,1]
    return dict(log_color_mad=np.median(abs(error)),broad_p95=np.percentile(abs(band),95),
                shading_residual_correlation=score(error),color_light_correlation=score(density),
                samples=int(valid.sum()))


def proposal(parent,folder,cfg,view):
    """Estimate broad pigmentation with a calibrated intrinsic prior and protected high spatial frequencies from the photograph."""
    from .local_fit import project
    cv.setNumThreads(8)
    opt=read(ROOT/'configs/restoration.json')['dermis']
    old=leakage(*reprojection(parent),view)
    observation,origin=prepare(view,folder)
    mapping=project(folder)
    with np.load(mapping) as src:
        xy=src['screen']-origin
        idx=src['index']
        w=src['trust']
    measured=sample(observation,xy)
    valid,pos=atlas_positions()
    x,y,z=pos.T
    ax=abs(x)
    ext=exterior_mask(valid)
    front=smooth((z-26.)/46.)*smooth((y+88.)/22.)*smooth((121.-y)/19.)*ext
    center=smooth((z-61.)/30.)*front
    lips=gray(TEX/'lip.png')[valid]
    eyes=np.exp(-((ax-31.)/22.5)**4-((y-33.)/14.)**4)*center
    brow=np.exp(-((ax-32.)/23.)**6-((y-50.)/7.)**4)*center
    muzzle=np.exp(-(ax/34.)**4-((y+24.)/12.)**2)*center*(1.-lips)
    chin=np.exp(-(ax/30.)**4-((y+53.)/12.)**2)*front
    wing=np.exp(-((ax-14.)/12.)**4-((y+.8)/8.)**2)*center
    neck=smooth((-y-64.)/19.)
    median=np.array(read(REPORT/'skin.json')['median_linear_rgb'],'f')
    base=load_rgb(parent/'albedo.png')
    prev=np.log(np.maximum(.003,linear(base[valid]))/median)
    scale=SIZE/4096.
    original_detail=prev-np.log(np.maximum(.003,linear(blur(base,4.4*scale)[valid]))/median)
    # Project round-specific evidence by registered barycentric coordinates. Where
    # this is impossible (under the nose and on the far side), use a local prior.
    dest=np.zeros((SIZE*SIZE,3),'f')
    dest[idx]=measured[:,:3]*w[:,None]
    pigment=dest.reshape(SIZE,SIZE,3)[valid]
    val=pigment.mean(1)
    pigment=val[:,None]+(pigment-val[:,None])*opt['chromatic_gain']
    influence=np.zeros(SIZE*SIZE,'f')
    influence[idx]=measured[:,3]*w
    detail=influence.reshape(SIZE,SIZE)[valid]
    # Melanin, redness and visible stubble remain after removing the dominant lighting.
    # Keep these distinct from the separate procedural pore displacement.
    pigment+=eyes[:,None]*np.array([-.065,-.113,-.124],'f')
    pigment+=brow[:,None]*np.array([-.118,-.109,-.101],'f')
    pigment+=wing[:,None]*np.array([.024,-.052,-.063],'f')
    pigment+=muzzle[:,None]*np.array([-.102,-.099,-.092],'f')
    pigment+=chin[:,None]*np.array([-.056,-.054,-.053],'f')
    # Preserve measured lips within their fitted contour. Suppress a secondary
    # image of the contact line, letting the fitted surfaces provide occlusion.
    reference_lip=np.array([-.246,-.833,-.662],'f')
    lip_detail=np.clip(prev-reference_lip,-.478,.46)
    lp=reference_lip+lip_detail*.492+np.clip(original_detail,-.18,.18)*.27
    lip_mix=smooth((lips-.03)/.84)
    pigment=pigment*(1.-lip_mix[:,None])+lp*lip_mix[:,None]
    # Model continuity over hidden skin and across atlas boundaries in 3D.
    inferred=(.043*noise3(pos,.24,110)+.049*noise3(pos,.53,329)+.017*noise3(pos,1.62,486))
    high=np.clip(original_detail,-.139,.134)
    pigment+=high*(.43+.32*lips-.31*muzzle-.15*eyes)[:,None]
    pigment+=(inferred+opt['visible_detail']*detail)[:,None]
    pigment+=noise3(pos,2.91,448)[:,None]*np.array([.025,-.018,-.048],'f')
    weight=np.clip(opt['neural_mix']*front+.11*eyes+.08*muzzle+.08*chin+.07*brow,0.,.98)
    weight=weight*(1.-lip_mix)+opt['lip_mix']*lip_mix
    corrected=prev+(pigment-prev)*weight[:,None]
    field=atlas_image(valid,srgb(np.clip(median*np.exp(corrected),.002,.88)))
    _,_,q,uv=load_level(0,1)
    field=match_seams(q,uv,pad(field,valid,24),10.*scale)
    png(folder/'albedo.png',field)
    png(folder/'broad_blend.png',atlas_image(valid,weight))
    png(folder/'simulated_chromophores.png',.5+atlas_image(valid,weight*inferred))
    del field,base,pigment,dest
    # Adjust the two PBR lobes with inverse signs, in bounded ranges.
    oil=np.zeros(SIZE*SIZE,'f')
    oil[idx]=measured[:,5]*w*measured[:,4]
    oil=blur(oil.reshape((SIZE,SIZE)),8.1*scale)
    for key,gain,lo,hi in [('specular',1.,.10,.52),('roughness',-.93,.337,.748)]:
        source=parent/(key+'.png')
        values=gray(source if source.exists() else TEX/(key+'.png'))
        response=np.clip(values+oil*gain*opt['oil_gain'],lo,hi)
        response=match_seams(q,uv,pad(response,valid,24)[:,:,None],10.*scale)
        png(folder/(key+'.png'),response.reshape((SIZE,SIZE)))
    cfg['material'].update(opt['tissue'])
    im,visible=reprojection(folder,True)
    new=leakage(im,visible,view)
    return dict(old=old,revised=new,gain=opt,seams=seam_statistics(q,uv,load_rgb(folder/'albedo.png')),
        reprojected=int(len(w)),caveat='Broad band is regularized by a scene prior. Light correlation is a diagnostic, not validation against a measured albedo.')


def criterion(parent,folder,before,after):
    info=read(folder/'changes.json')['updates']
    a,b=info['old'],info['revised']
    return b['log_color_mad']<a['log_color_mad'] and b['broad_p95']<a['broad_p95'],dict(old=a,new=b)


def spatial_correction(rgb,render,trusted,scale,texture_gain):
    log=np.clip(np.log((linear(rgb)+.012)/(linear(render)+.012)),-.76,.68)
    def normalized(s):
        weights=blur(trusted,scale*s)
        return blur(log*trusted[:,:,None],s*scale)/np.maximum(.22,weights[:,:,None])
    broad=normalized(23.)
    mid=normalized(4.2)
    small=normalized(1.68)
    src=np.log(.028+cv.cvtColor(linear(rgb),cv.COLOR_RGB2GRAY))
    texture=np.clip(src-blur(src,1.37*scale),-.19,.18)
    return (.73*broad+.92*(mid-broad)+.58*(small-mid)+texture_gain*texture[:,:,None])*trusted[:,:,None]


def spectrally_bounded(anchor,current,delta,lip,tone,tint):
    """Clamp achromatic and spectrally selective corrections independently in log space."""
    change=np.log(np.maximum(.001,current)/np.maximum(.001,anchor))+delta
    diffuse=np.mean(change,axis=1)
    residual=change-diffuse[:,None]
    t=tone+lip*.31
    c=tint+lip*.245
    saturation=np.maximum(1.,np.max(abs(residual),axis=1)/c)
    offset=np.clip(diffuse,-t,t)[:,None]+residual/saturation[:,None]
    return np.clip(anchor*np.exp(offset),.002,.849)


def update(anchor,old,folder,cfg,view,options,index,strength):
    from .local_fit import project,fit_response,simulate
    cv.setNumThreads(8)
    rgb=view['rgb'].astype('f')/255.
    render=load_rgb(old/'matched.png',rgb.shape[1::-1])
    px=view['row']['face_width_px']/710.
    ms=masks(view)
    region=sample_regions(view)
    # Photometric adjustments and UV gradient are separated. Apply the
    # fitted camera change to the preview before computing the UV direction.
    confidence=region['skin']*1.+region['lips']*.48+region['periocular']*.84+region['beard']*.64
    params=cfg['camera']
    base=srgb(linear(render**params['gamma'])/2.**params['exposure'])
    best=fit_response(base,rgb,confidence)
    for i,key in enumerate(['exposure','gamma']):
        params[key]+=(best[i]-params[key])*.74*strength/(1.+index*.46)
    expected=simulate(base,params['exposure'],params['gamma'])
    guard=inflate(np.maximum.reduce([ms[k] for k in ('frame','eyes','nostrils')]),3.8*px)
    trust=(1.-blur(guard,3.*px))*(1.-ms['scalp'])*(1.-.83*ms['brow'])
    trust*=(1.-protected(view))*blur(ms['skin'],3.1*px)
    trust*=1.-.31*region['beard']
    feedback=spatial_correction(rgb,expected,trust,px,options['source_gain']/(1.+index)**2)
    path=anchor/'registered.npz'
    if not path.is_file():
        path=project(anchor)
    with np.load(path) as mapping:
        pixel,ids,w=mapping['screen'],mapping['index'],mapping['trust']
    w*=.47+.53*gray(anchor/'trusted.png').ravel()[ids]
    change=sample(feedback,pixel)*w[:,None]*strength*options['uv_gain']
    lip=sample(ms['lip'],pixel)
    change*=1.+.34*lip[:,None]
    source=load_rgb(anchor/'albedo.png').reshape(-1,3)
    texture=load_rgb(old/'albedo.png')
    dest=texture.reshape(-1,3)
    candidate=spectrally_bounded(linear(source[ids]),linear(dest[ids]),change,lip,
                                options['tone_range'],options['tint_range'])
    mean=np.mean(abs(srgb(candidate)-dest[ids]))
    dest[ids]=srgb(candidate)
    uv_map=pad(texture,np.load(RAW/'valid.npy'),24)
    _,_,q,uv=load_level(0,1)
    corrected=match_seams(q,uv,uv_map,10.*SIZE/4096)
    png(folder/'albedo.png',corrected)
    png(folder/'feedback_signal.png',.5+feedback)
    im,valid=reprojection(folder,True)
    result=leakage(im,valid,view)
    write(folder/'seams.json',seam_statistics(q,uv,corrected))
    cfg['quality']=options['quality']
    if index==0:
        cfg['material'].update(options['tissue'])
        cfg['material']['pores'].update(options['pores'])
        cfg['groom'].update(options['groom'])
    return dict(visible_average_change=mean,dermis=cfg['material'],settings=options,
            measured_leakage=result,camera=params,desired_response=best,overlap=len(w))


def optimize(anchor,trial,tag='diffuse',opt=None):
    from .feedback import update_search,stop_reason,improved
    options=opt or read(ROOT/'configs/restoration.json')['optimization']
    state=dict(rounds=[],best=None,stalled=0,rejected=0,elapsed_s=0.,limits=options)
    update_search(state,anchor.name,read(anchor/'metrics.json'),0.,options)
    while not stop_reason(state,options):
        index=len(state['rounds'])-1
        parent=WORK/state['best']
        def step(old,folder,cfg,view):
            """Alternate camera response and colour updates, with surface and chromatic regularization."""
            strength=.963**index*.53**state['rejected']
            return update(anchor,old,folder,cfg,view,options,index,strength)
        def criterion(p,d,a,b):
            return improved(a,b),dict(loss_before=a['loss'],loss_rendered=b['loss'])
        label=f'{tag}_{index+1:02d}'
        trial(parent,label,step,criterion)
        after=read(WORK/label/'metrics.json')
        changes=read(WORK/label/'changes.json')
        row=update_search(state,label,after,changes['result']['elapsed_s'],options)
        row.update(pigment=changes['updates']['measured_leakage'])
        state.update(reason=stop_reason(state,options))
        write(WORK/(tag+'_search.json'),state)
    return WORK/state['best']
