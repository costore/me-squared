"""Reduce tangential colour drift while retaining local measured pigment variations."""
import numpy as np
import cv2 as cv
from .common import ROOT,REPORT,CP,TEX,read,write
from .feedback import load_rgb
from .regions import blur,smooth,srgb,linear,masks,inflate
from .generate_textures import SIZE,RAW,load_level,noise3,png,pad,_gutter
from .intrinsic import atlas_positions,atlas_image,exterior_mask,gray
from .mesh_audit import match_seams,seam_statistics
from .raster import sample
from .local_fit import project
from .finish_skin import shading_field


def lateral_weight(pos):
    x,y,z=pos.T
    return smooth((abs(x)-31.)/28.)*smooth((z-23.)/34.)*smooth((y+79.)/32.)*smooth((96.-y)/43.)


def normalize_skin(offset,broad,mask):
    return offset-mask[:,None]*.866*broad


def local_details(view,parent,region):
    img=view['rgb'].astype('f')/255.
    scale=view['row']['face_width_px']/710.
    v=cv.cvtColor(linear(img),cv.COLOR_RGB2GRAY)
    gray=np.log(v+.029)
    detail=blur(gray,.48*scale)-blur(gray,1.92*scale)
    # Only inject measured frequencies from unobstructed skin. The registered
    # projection excludes regions close to touching facial surfaces.
    ms=masks(view)
    reject=inflate(np.maximum.reduce([ms['frame'],ms['eyes'],ms['nostrils']]),4.7*scale)
    mask=(1.-blur(reject,3.5*scale))*ms['skin']*(1.-ms['brow'])*(1.-ms['scalp'])
    mask*=1.-shading_field(view)
    residual=np.clip(detail,-.23,.23)*mask
    filename=parent/'registered.npz'
    if not filename.is_file():
        filename=project(parent)
    with np.load(filename) as src:
        x,idx,w=src['screen'],src['index'],src['trust']
    flat=region.ravel()
    out=np.zeros_like(flat)
    out[idx]=sample(residual,x)*w*flat[idx]
    return out.reshape(region.shape)


def inspect(field,valid,region,scale):
    # Ignore individual pores and report colour changes on the scale of
    # the unwanted profile band. Work in the chart with no UV seam here.
    y=cv.cvtColor(field,cv.COLOR_RGB2GRAY)
    s=blur(y,7.5*scale)
    g=np.hypot(*np.gradient(s))[valid]*scale
    border=g[region>.85]*255
    return dict(p50_gradient=float(np.median(border)),
                p95_gradient=float(np.percentile(border,95)),
                p99_gradient=float(np.percentile(border,99)))


def proposal(parent,folder,cfg,view):
    """Blend foreshortened lateral pigmentation, suppress orbital ringing, restore observed high-band detail."""
    cv.setNumThreads(8)
    opt=read(ROOT/'configs/polish.json')['lateral']
    valid,pos=atlas_positions()
    ext=exterior_mask(valid)
    x,y,z=pos.T
    ax=np.abs(x)
    scale=SIZE/4096.
    lateral=lateral_weight(pos)*ext
    transition=lateral*smooth((z-56.)/12)*smooth((91.-z)/12)
    front=smooth((z-35.)/34.)*ext
    e=np.exp(-((ax-34.)/29.)**6-((y-31.)/20.)**6)*front
    o=e*smooth((ax-34.)/11.)
    supra=np.exp(-((y-52.)/8.)**4-((ax-32.)/24.)**4)*front
    philtrum=np.exp(-((y+19.)/8.5)**4-(x/20.)**4)*front
    wings=np.exp(-((ax-16.)/9.)**4-((y-6.)/15.)**4)*front
    lip=gray(TEX/'lip.png')[valid]
    median=np.array(read(REPORT/'skin.json')['median_linear_rgb'],'f')
    a=load_rgb(parent/'albedo.png')
    old=inspect(a,valid,transition,scale)
    # A broad variation across the visible-to-inferred boundary must not be
    # mistaken for skin pigment when it came from grazing diffuse division.
    offset=np.log(np.maximum(.002,linear(a[valid]))/median)
    broad=np.log(np.maximum(.002,linear(blur(a,21.*scale)[valid]))/median)
    smooth_log=np.log(np.maximum(.002,linear(blur(a,5.85*scale)[valid]))/median)
    narrow=offset-smooth_log
    upper=np.exp(-((y-80.)/30.)**4-(x/52.)**4)*front
    reduce=np.clip(.44*e+.51*o+.21*lateral+.26*upper+.42*supra+.27*wings,0.,.97)
    delta=local_details(view,parent,atlas_image(valid,np.minimum(.84,.49*e+.195*lateral+.22*upper+.21*o)))[valid]
    offset-=narrow*reduce[:,None]
    offset+=delta[:,None]
    priors=np.clip(lateral*opt['amount']+o*.30+wings*.25+.17*supra,0.,1.)
    new=normalize_skin(offset,broad,priors)
    # Reduce the bright cyan-tinted lip border without changing its measured
    # contour, lipstick-free colour or the darker contact between the lips.
    channel=new.mean(1)
    chroma=new-channel[:,None]
    stain=(1.-lip)*philtrum
    new-=stain[:,None]*(.59*np.maximum(channel,.0)[:,None]+.34*chroma)
    new+=stain[:,None]*np.array([-.045,-.034,-.038],'f')
    # Forehead has valid measured colour. Retain blemishes over a microscale
    # noise floor that is explicitly saved as an inference.
    pigment=noise3(pos,.24,148)*.067+noise3(pos,.58,358)*.052
    cheek=smooth((ax-17.)/17.)*smooth((y+64.)/42.)*smooth((24.-y)/22.)*front
    warm=noise3(pos,2.8,245)
    mod=np.clip(.31*front+.66*lateral+.47*reduce+.42*cheek,0.,1.)
    new+=mod[:,None]*(pigment[:,None]+warm[:,None]*np.array([.023,-.023,-.045],'f'))
    new+=lateral[:,None]*np.array([.008,-.007,-.019],'f')
    synth=atlas_image(valid,pigment*mod)
    png(folder/'inferred_pigment.png',.5+synth)
    field=atlas_image(valid,srgb(np.clip(median*np.exp(new),.002,.85)))
    field=pad(field,valid,24)
    _,_,q,u=load_level(0,1)
    field=match_seams(q,u,field,10.*scale)
    png(folder/'albedo.png',field)
    report=dict(before=old,after=inspect(field,valid,transition,scale),
                seam=seam_statistics(q,u,field),band_area=int((transition>.85).sum()))
    cfg['material']['pores'].update(opt['micro'])
    cfg['material'].update(opt['material'])
    cfg['groom']['specular']['scalp']=opt['scalp_reflection']
    cfg['groom']['scalp_radius']=opt['scalp_radius']
    write(folder/'surface.json',report)
    return dict(diagnostics=report,inferred_pigment_std=float(np.std(pigment)),surface=cfg['material'])


def criterion(parent,folder,before,after):
    report=read(folder/'surface.json')
    return report['after']['p95_gradient']<report['before']['p95_gradient'],report


def optical_falloff(source,target,region,scale):
    """Recover broad cheek value but spread the correction across the camera's grazing boundary."""
    return target+blur(source-target,scale)*region[:,:,None]


def balanced(parent,folder,cfg,view):
    """Recover the observed broad cheek contrast without the previous sharp projection boundary."""
    from .attribution import study
    from .finish_skin import remove_cast
    from .feedback import WORK
    from .regions import stroke
    from .reconstruct_face import restore
    cv.setNumThreads(8)
    soft=WORK/'p11_lateral'
    checks=study(parent,soft,view)
    valid,pos=atlas_positions()
    x,y,z=pos.T
    ext=exterior_mask(valid)
    front=smooth((z-32.)/33.)*ext
    scale=SIZE/4096.
    s=read(ROOT/'configs/polish.json')['balance']
    current=load_rgb(soft/'albedo.png')
    broad=load_rgb(parent/'albedo.png')
    vulnerability=max(0.,-checks['forward'].get('outer',0))
    gain=np.clip(.75+vulnerability*5.,.76,s['max_gain'])
    alpha=np.clip(smooth((np.abs(x)-15.)/31.)*front,0.,1.)
    # Keep all observed low frequencies, recover only slowly varying colour
    # across the transition where individual photometric samples are unreliable.
    field=optical_falloff(broad,current,atlas_image(valid,alpha*gain),s['falloff_px']*scale)
    eye=np.exp(-((abs(x)-33.)/22.)**4-((y-34.)/13.)**4)*front
    extra=np.clip(.51*eye+.20*front*(1.-alpha),0.,.8)
    residual=blur(broad-field,4.7*scale)
    field[valid]+=residual[valid]*extra[:,None]
    shape=view['rgb'].shape[:2]
    reject=np.zeros(shape,'f')
    for item in view['ann'].get('nose_cast_edges',[]):
        reject=np.maximum(reject,blur(stroke(shape,item['path'],item['width']),item['feather']))
    if np.max(reject)>.01:
        # These particular shadows are not co-located with the frame itself.
        cam=restore(CP/'03_relief')[0].cameras[0]
        idx=(abs(x)<27.)&(z>86.)&(y>2.)&(y<51.)&ext
        high=np.zeros(len(x),'f')
        high[idx]=sample(reject,cam.project(pos[idx]))
        high=smooth((high-.013)/.63)
        uv_reject=atlas_image(valid,high)
        png(folder/'bridge_shadows.png',uv_reject)
        field=remove_cast(field,valid,uv_reject,scale)
        # Use unoccluded adjacent skin to replace only missing local frequency content.
        data=field[valid]
        data*=1.+(.045*noise3(pos,.338,887)*high)[:,None]
        field[valid]=data
    _,_,q,uv=load_level(0,1)
    transition=lateral_weight(pos)*ext*smooth((z-56.)/12)*smooth((91.-z)/12)
    new=match_seams(q,uv,pad(field,valid,24),10.*scale)
    png(folder/'albedo.png',new)
    report=dict(gain=gain,original=inspect(broad,valid,transition,scale),
                uniform=inspect(current,valid,transition,scale),balanced=inspect(new,valid,transition,scale),
                seam=seam_statistics(q,uv,new),fixed_alignment_sensitivity=checks)
    cfg['material'].update(read(soft/'params.json')['material'])
    cfg['groom']['specular']['scalp']=s['scalp_reflection']
    cfg['groom']['scalp_length']=s['scalp_length']
    cfg['glasses']['rim_roughness']=.097
    write(folder/'balance.json',report)
    return report


def compare_transition(parent,folder,before,after):
    report=read(folder/'balance.json')
    return report['balanced']['p95_gradient']<report['original']['p95_gradient']*.89,report
