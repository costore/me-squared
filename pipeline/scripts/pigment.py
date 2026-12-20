"""Regularized local appearance updates on the measured geometry. No view-dependent skin terms."""
import cv2 as cv
import numpy as np
from .common import ROOT,CP,TEX,REPORT,read,write
from .feedback import WORK,load_rgb,update_search,stop_reason,improved
from .evaluate import sample_regions
from .regions import masks,smooth,blur,inflate,srgb,linear
from .generate_textures import load_level,png,pad,SIZE,RAW,noise3
from .mesh_audit import seam_statistics,match_seams
from .dermal_solver import continuation,shared_indices
from .intrinsic import gray,atlas_positions,exterior_mask,atlas_image
from .reflectance import protected,reprojection,leakage
from .local_fit import project,simulate,fit_response
from .raster import sample


def gradient(photo,match,trust,scale,gamma,gains):
    """Lighting residuals in four spatial bands, extended across missing observations."""
    a=np.asarray(photo,'f')**gamma
    b=np.asarray(match,'f')**gamma
    delta=np.log((linear(a)+.016)/(linear(b)+.016))
    delta=.79*np.tanh(delta/.79)
    support=np.clip(trust.astype('f'),0.,1.)
    # Keep only a slow change under an occluder and across its edge.
    field=continuation(delta,support,scale)
    broad=blur(field,27.*scale)
    soft=blur(field,8.1*scale)
    mid=blur(field,2.35*scale)
    narrow=blur(field,.87*scale)
    return (gains[0]*broad+gains[1]*(soft-broad)+gains[2]*(mid-soft)
            +gains[3]*(narrow-mid)*support[:,:,None])


def soften_lips(texture,coverage,scale,gain):
    """Reduce a painted edge on the vermilion. Leave the rest of the face untouched."""
    weight=np.asarray(coverage,'f')
    profile=np.minimum(1.,4.8*blur(weight,6.85*scale))
    profile*=np.minimum(1.,4.8*(1.-blur(weight,6.85*scale)))
    return texture+(blur(texture,4.3*scale)-texture)*(profile*gain)[:,:,None]


def bound_delta(offset,tone,chroma):
    lum=offset.mean(1)
    tint=offset-lum[:,None]
    chroma=np.asarray(chroma)
    weight=np.minimum(1.,chroma/np.maximum(.0001,np.max(np.abs(tint),axis=1)))
    return (tone*np.tanh(lum/tone))[:,None]+weight[:,None]*tint


def write_color(folder,valid,linear_color):
    atlas=atlas_image(valid,srgb(np.clip(linear_color,.001,.85)))
    _,_,q,u=load_level(0,1)
    field=match_seams(q,u,pad(atlas,valid,24),10.*SIZE/4096.)
    png(folder/'albedo.png',field)
    data=seam_statistics(q,u,field)
    write(folder/'seams.json',data)
    return data


def measure(folder,view):
    im,valid=reprojection(folder,True)
    if (CP/'11_illumination/observed.npz').is_file():
        return leakage(im,valid,view)
    return dict(measured=False)


def adjust_material(parent,folder,cfg,view):
    """Recover broad lip gradients, correct chin and orbital pigment, and tune skin response under grazing illumination."""
    cv.setNumThreads(7)
    opt=read(ROOT/'configs/precision.json')['appearance']
    valid,pos=atlas_positions()
    ext=exterior_mask(valid)
    x,y,z=pos.T
    k=abs(x)
    fore=ext*smooth((z-48.)/36.)
    nose=fore*np.exp(-(k/21.)**4-((y-9.)/25.)**4)
    orbit=fore*np.exp(-((k-31.)/21.)**4-((y-33.)/15.)**2)
    jaw=fore*np.exp(-(k/27.)**4-((y+52.)/13.8)**4)
    beard=fore*np.exp(-(k/33.)**4-((y+20.)/12.1)**4)
    auricle=ext*smooth((k-72.)/8.)*smooth((50.-y)/14.)*smooth((y+29.)/21.)*smooth((32.-z)/15.)
    cheek=fore*np.exp(-((k-43.)/21.)**4-((y+8.)/26.)**4)
    lip_full=gray(TEX/'lip.png')
    lip=lip_full[valid]
    # Smooth only the sharp transition of a UV mask. Keep residual striae in the lip.
    base=linear(load_rgb(parent/'albedo.png'))
    softened=soften_lips(base,lip_full,SIZE/4096.,opt['soften'])
    tex=softened[valid]
    del softened
    center=np.array(read(REPORT/'skin.json')['median_linear_rgb'],'f')
    log=np.log(np.maximum(tex,.001)/center)
    coarse=blur(np.log(np.maximum(.001,base)/center),14.*SIZE/4096.)[valid]
    del base
    # Isolate lip chroma from warm direct flash and soften the sharp cupid's bow boundary.
    ratio=log-log.mean(axis=1,keepdims=True)
    neutral=log.mean(1,keepdims=True)
    tint=ratio*(1.-opt['lip_desaturate']*lip)[:,None]
    log=neutral+tint
    log+=lip[:,None]*np.array([.074,.108,.138],'f')
    log-=np.clip((.48*jaw+.15*cheek+.21*nose+.26*orbit)*np.maximum(coarse.mean(1),0.),0.,.42)[:,None]
    log-=((.127*jaw+.065*beard)*(1.-lip))[:,None]
    log+=auricle[:,None]*np.array([.125,-.043,-.116],'f')
    # Minute reflectance variation away from the JPEG's valid frequency band.
    speckle=noise3(pos,.251,7824)*.041+noise3(pos,.63,123)*.018
    blood=noise3(pos,3.24,3829)*.046+noise3(pos,1.08,782)*.026
    influence=(.53+.41*cheek+.26*beard+.41*orbit+.35*auricle)*ext
    log+=influence[:,None]*(speckle[:,None]+blood[:,None]*np.array([.92,-.72,-1.12],'f'))
    seams=write_color(folder,valid,center*np.exp(log))
    del coarse,ratio,log,tex,tint
    cfg['material'].update(opt['tissue'])
    cfg['material']['pores'].update(opt['pores'])
    cfg['quality']=opt['samples']
    _,_,q,uv=load_level(0,1)
    for key,shift,lo,hi in [('roughness',-.026*cheek-.071*lip-.048*orbit-.037*nose,.32,.74),
            ('specular',.025*nose+.049*lip+.016*orbit,.12,.46),
            ('subsurface',.09*auricle+.037*lip+.036*orbit,.1,.58)]:
        f=folder/(key+'.png')
        values=gray(f if f.is_file() else TEX/(key+'.png'))
        values[valid]=np.clip(values[valid]+shift,lo,hi)
        png(f,match_seams(q,uv,pad(values,valid,24),10.*SIZE/4096.))
    return dict(albedo=measure(folder,view),settings=opt,seams=seams,
                simulated='Noise in the material is generated in millimetre surface space, not measured pores.')


def material_check(parent,folder,before,after):
    parts=['lips','beard','skin','nose','periocular']
    def score(metrics):
        return np.array([metrics['regions'][key]['delta_e76'] for key in parts])
    a,b=map(score,[before,after])
    return np.mean(b)<np.mean(a),dict(regions=parts,previous=a,current=b)


def camera_update(goal,current,previous,support,amount):
    from scipy.optimize import least_squares
    exposure=previous['exposure']
    gamma=previous['gamma']
    # Remove just the calibrated display response. Saturated pixels are not invertible.
    base=srgb(linear(current**gamma)/(2.**exposure))
    mask=(support>.04)&(current.max(axis=2)<.976)&(goal.max(axis=2)<.982)
    valid=mask&(goal.min(axis=2)>.058)
    step=max(1,int(valid.sum()//28000))
    data=base[valid][::step].astype(float)
    target=goal[valid][::step].astype(float)
    weights=np.sqrt(support[valid][::step,None])
    def residual(parameters):
        return ((simulate(data,*parameters)-target)*weights).ravel()
    low,high=[-.44,.616],[.68,1.28]
    seed=np.clip([exposure,gamma],low,high)
    best=least_squares(residual,seed,loss='cauchy',f_scale=.042,bounds=(low,high)).x
    step=seed+amount*(best-seed)
    params={**previous,'exposure':step[0],'gamma':step[1]}
    return simulate(base,*step),params,best


def trusted_skin(view,scale):
    m=masks(view)
    optical=inflate(np.maximum.reduce([m[k] for k in ('frame','nostrils','eyes')]),4.*scale)
    edges=blur(inflate(optical,4.*scale),2.1*scale)
    exclude=np.maximum.reduce([optical,edges,protected(view),inflate(m['scalp'],3.*scale)])
    return np.clip((1.-exclude)*(1.-m['brow']*.905)*m['skin'],0.,1.)


def refine(anchor,old,folder,cfg,view,index,strength,options):
    cv.setNumThreads(8)
    scale=view['row']['face_width_px']/710.
    photo=view['rgb'].astype('f')/255.
    match=load_rgb(old/'matched.png',photo.shape[1::-1])
    regions=sample_regions(view)
    w=regions['skin']*1.+regions['periocular']*.67+regions['lips']*.61+regions['beard']*.72
    amount=options['exposure_gain']*strength/(1.+index*.552)
    next_img,cam,best=camera_update(photo,match,cfg['camera'],w,amount)
    cfg.update(camera=cam,quality=options['samples'])
    support=trusted_skin(view,scale)
    update=gradient(photo,next_img,support,scale,cam['gamma'],options['bands'])
    # Optical occlusion is invisible skin. Interpolate only the slowest colour
    # through this region, without introducing the edge of a binary mask.
    masked=blur(support,8.1*scale)
    update*=((.47+.53*masked)*options['gain']*strength)[:,:,None]
    png(folder/'change.png',.5+.76*update)
    path=anchor/'registered.npz'
    if not path.is_file():
        path=project(anchor)
    valid=np.load(RAW/'valid.npy')
    with np.load(path) as mapping:
        index_field=mapping['index']
        useful,uv_ids=shared_indices(valid,index_field)
        px=mapping['screen'][useful]
        trust=mapping['trust'][useful]
    ax=index_field[useful]
    extra=sample(np.dstack([update,blur(regions['beard'].astype('f'),9.*scale),
           blur(regions['periocular'].astype('f'),9.*scale),blur(regions['forehead'].astype('f'),8.*scale)]),px)
    lip=gray(TEX/'lip.png').ravel()[ax]
    beard,eyes,fore=extra[:,3:].T
    bound=options['tone_limit']*(1.-.245*beard-.147*eyes-.094*fore)+.079*lip
    tint=options['chroma_limit']*(1.-.23*eyes)+lip*.02
    add=extra[:,:3]*trust[:,None]
    first=linear(load_rgb(anchor/'albedo.png').reshape(-1,3)[ax])
    previous=linear(load_rgb(old/'albedo.png')[valid])
    difference=np.log(np.maximum(.002,previous[uv_ids])/np.maximum(.002,first))
    adjusted=bound_delta(difference+add,bound,tint)
    moved=first*np.exp(adjusted)
    gain=np.mean(abs(srgb(moved)-srgb(previous[uv_ids])))
    previous[uv_ids]=moved
    del difference,extra,first,adjusted,add,moved
    seams=write_color(folder,valid,previous)
    del previous
    return dict(amount=amount,strength=strength,settings=options,skin_color=measure(folder,view),seams=seams,
                projected=len(uv_ids),mean_srgb_change=gain,camera=cam,fitted=best)


def search(anchor,trial,tag='tone',options=None):
    settings=options or read(ROOT/'configs/precision.json')['calibration']
    state=dict(rounds=[],best=None,stalled=0,rejected=0,elapsed_s=0.,limits=settings)
    update_search(state,anchor.name,read(anchor/'metrics.json'),0.,settings)
    while not stop_reason(state,settings):
        idx=len(state['rounds'])-1
        parent=WORK/state['best']
        step=settings['decay']**idx*.46**state['rejected']
        def proposal(old,folder,cfg,view):
            """Estimate display response, then adjust four spatial bands of diffuse pigment on registered, visible skin."""
            return refine(anchor,old,folder,cfg,view,idx,step,settings)
        def criterion(p,d,prev,now):
            return improved(prev,now),dict(previous_loss=prev['loss'],new_loss=now['loss'])
        label=f'{tag}_{idx+1:02d}'
        trial(parent,label,proposal,criterion)
        changes=read(WORK/label/'changes.json')
        metrics=read(WORK/label/'metrics.json')
        row=update_search(state,label,metrics,changes['result']['elapsed_s'],settings)
        row.update(pigment=changes['updates']['skin_color'],seams=changes['updates']['seams'])
        state.update(reason=stop_reason(state,settings))
        write(WORK/(tag+'_search.json'),state)
    return WORK/state['best']
