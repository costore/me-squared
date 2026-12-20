"""Final registered UV optimisation. Use real relit image residuals and mask occlusion."""
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from .common import CONFIG,CP,ROOT,read,write
from .generate_textures import RAW,atlas_lookup,load_level,pad,png
from .feedback import load_rgb,WORK
from .raster import rasterize,interpolate,sample
from .regions import smooth,linear,srgb,blur,masks,inflate
from .evaluate import sample_regions
from .intrinsic import occlusion_border,surface_support,gray
from .face_model import triangulate
from .bake import recompute
from .reconstruct_face import restore


def simulate(rgb,exposure,gamma):
    return np.clip(srgb(linear(rgb)*2**exposure),0.,1.)**(1./gamma)


def fit_response(original,photo,weight):
    active=weight>.015
    a=original[active][::13].astype(float)
    b=photo[active][::13].astype(float)
    w=np.sqrt(weight[active][::13,None])
    def objective(p):
        return ((simulate(a,*p)-b)*w).ravel()
    return least_squares(objective,[0.,1.],loss='cauchy',f_scale=.047,
                         bounds=([-.4,.80],[.56,1.13])).x


def spatial_residual(a,b,trust,scale):
    delta=np.clip(np.log((linear(a)+.013)/(linear(b)+.013)),-.77,.68)
    def neighbourhood(radius):
        xy=blur(delta*trust[:,:,None],radius*scale)
        trust_blur=blur(trust,radius*scale)
        return xy/np.maximum(.31,trust_blur[:,:,None])
    wide=neighbourhood(24.)
    mid=neighbourhood(3.15)
    detail=neighbourhood(.83)
    # Relative to the prior pass, bound the wide band more than the
    # mid-frequency differences encoding individual skin features.
    update=wide*.69+(mid-wide)*.88+(detail-mid)*.59
    return update*trust[:,:,None]


def clean_feedback(photo,render,trust,reject,scale,source_gain=.44):
    """Only the observed image supplies high frequency luminance above the trustworthy band."""
    keep=trust*(1.-reject)
    delta=np.clip(np.log((linear(photo)+.015)/(linear(render)+.015)),-.66,.66)
    def normalized(s):
        b=blur(keep,s*scale)
        return blur(keep[:,:,None]*delta,s*scale)/np.maximum(.28,b[:,:,None])
    fine=normalized(1.72)
    broad=normalized(16.5)
    gray=cv.cvtColor(linear(photo),cv.COLOR_RGB2GRAY)
    log=np.log(.028+gray)
    high=np.clip(log-blur(log,1.43*scale),-.204,.21)
    return (broad*.59+(fine-broad)*.72+source_gain*high[:,:,None])*keep[:,:,None]


def limit_update(base,current,increment,local):
    a=np.maximum(base,.0009)
    offset=np.log(np.maximum(current,.0009)/a)+increment
    limit=local[:,None]
    lo=(-.45-.43*limit)
    hi=(.42+.22*limit)
    return np.clip(a*np.exp(np.clip(offset,lo,hi)),.002,.83)


def project(folder):
    """Re-rasterize the exact mesh after lip, eyelid and nasal corrections."""
    v,_,q,uv=load_level(0,1)
    v+=np.load(folder/'delta.npy')
    normals=recompute(v,q)
    cam=restore(CP/'03_relief')[0].cameras[0]
    tri=triangulate(q)
    depth,ii,_=rasterize(cam.project(v),triangulate(q[:11144*4]),cam.depth(v),cam.w,cam.h,True)
    idx,bary=atlas_lookup(q,uv)
    valid=idx>=0
    pos=interpolate(v,tri,idx,bary)[valid]
    norm=interpolate(normals,tri,idx,bary)[valid]
    ext=idx[valid]%len(q)<11144*4
    delta=cam.origin.astype('f')-pos
    cosine=np.sum(norm*delta,axis=1)/np.maximum(1.e-4,np.linalg.norm(delta,axis=1))
    pix=cam.project(pos).astype('f')
    z=cam.depth(pos)
    trust=smooth((cosine-.25)/.46)*smooth((1.6-abs(sample(depth,pix)-z))/1.35)*surface_support(pos)
    trust*=1.-occlusion_border(pos)
    trust*=ext
    x,y,c=pos.T
    # Allow finer lip and cheek colours. Preserve the smooth transition at
    # an inferred rather than measured profile, neck, and back of head.
    trust*=smooth((c-44.)/39.)*smooth((y+84)/14.)*smooth((120.-y)/22.)
    keep=trust>.001
    index=np.flatnonzero(valid)[keep].astype('i')
    p=folder/'registered.npz'
    np.savez(p,screen=pix[keep],index=index,trust=trust[keep].astype('f'))
    return p


def update_pixels(parent,folder,cfg,view,opt,round_id,strength,anchor):
    rgb=view['rgb'].astype('f')/255.
    size=rgb.shape[1::-1]
    render=load_rgb(parent/'matched.png',size)
    regions=sample_regions(view)
    ms=masks(view)
    scale=view['row']['face_width_px']/710.
    weight=regions['skin']*1.+regions['lips']*.64+regions['periocular']*.73+regions['hair']*.041
    old=cfg['camera']
    old_exp=old.get('exposure',.0)
    old_gamma=old.get('gamma',1.)
    original=srgb(linear(render**old_gamma)/2**old_exp)
    target_exp,target_gamma=fit_response(original,rgb,weight)
    gain=.76*strength/(1+.58*round_id)
    new_exp=old_exp+(target_exp-old_exp)*gain
    new_gamma=old_gamma+(target_gamma-old_gamma)*gain
    expected=simulate(original,new_exp,new_gamma)
    old.update(exposure=new_exp,gamma=new_gamma)
    protected=inflate(np.maximum.reduce([ms['eyes'],ms['frame'],ms['nostrils']]),3.8*scale)
    trust=(1.-blur(protected,2.8*scale))*(1.-ms['scalp'])*(1.-ms['brow']*.92)
    trust*=1.-regions['beard']*.53
    trust*=blur(ms['skin'],4*scale)
    # Don't re-imprint lens shadows at the expense of relightability.
    projection=anchor/'registered.npz'
    if not projection.exists():
        projection=project(anchor)
    if opt.get('suppress_artifacts'):
        from .finish_skin import shading_field
        rejected=smooth(shading_field(view)/.72)
        residual=clean_feedback(rgb,expected,trust,rejected,scale,
                                source_gain=opt['source_gain']/(1.+round_id)**1.94)
    else:
        residual=spatial_residual(rgb,expected,trust,scale)
    confidence=gray(anchor/'trusted.png').ravel()
    with np.load(projection) as src:
        pix,index,w=src['screen'],src['index'],src['trust']
    w*=.31+.69*confidence[index]
    lip=sample(ms['lip'],pix)
    delta=sample(residual,pix)
    delta*=w[:,None]*strength*opt['uv_gain']
    delta*=1.+.36*lip[:,None]
    origin=load_rgb(anchor/'albedo.png').reshape(-1,3)
    previous=load_rgb(parent/'albedo.png')
    view_flat=previous.reshape(-1,3)
    corrected=limit_update(linear(origin[index]),linear(view_flat[index]),delta,lip)
    view_flat[index]=srgb(corrected)
    field=pad(previous,np.load(RAW/'valid.npy'),23)
    if opt.get('suppress_artifacts'):
        from .mesh_audit import match_seams,seam_statistics
        _,_,q,uv=load_level(0,1)
        field=match_seams(q,uv,field,10.)
        write(folder/'seams.json',seam_statistics(q,uv,field))
        cfg['quality']=opt['quality']
    png(folder/'albedo.png',field)
    png(folder/'feedback_signal.png',.5+residual)
    return dict(overlap_texels=len(w),mean_visible_change=np.mean(np.abs(delta)),
                max_log_step=np.max(abs(delta)),camera_fit=[target_exp,target_gamma],
                previous_response=[old_exp,old_gamma],response=[new_exp,new_gamma])


def steer_material(cfg,metrics,i,strength):
    """Small bounded changes per region. The residual remains an observation, not a texture."""
    rm=metrics['regions']
    def ratio(key,field='luma'):
        if not rm.get(key):
            return 1.
        return rm[key][field+'_photo']/max(.5,rm[key][field+'_render'])
    lr=strength/(1.+.4*i)
    old=cfg['groom']
    for name,region,power,lo,hi in [('brows','brows',1.40,.59,1.05),('scalp','hair',.91,.75,1.15),
               ('beard','beard',1.3,.42,.97),('lashes','eyes',1.12,.75,1.21)]:
        r=np.clip(ratio(region),.77,1.31)
        old[name+'_radius']=np.clip(old[name+'_radius']/r**(power*lr),lo,hi)
    if i==0:
        old['scalp_length']=.91
        old['brows_length']=.94
    for part in ('scalp','brows','beard'):
        key={'scalp':'hair','brows':'brows','beard':'beard'}[part]
        if 'specular' in old and part in old['specular']:
            gain=old['specular'][part]
            contrast=np.clip(ratio(key,'contrast'),.80,1.24)
            old['specular'][part]=np.clip(gain/(contrast**(.47*lr)),.16,.82)
    scale=np.clip(ratio('glasses'),.84,1.13)
    cfg['glasses']['rim']=np.clip(cfg['glasses']['rim']/scale**lr,.84,1.35)
    for key,lower,upper in [('sclera',.143,.34),('iris',.33,.83)]:
        cfg['eyes'][key]=np.clip(cfg['eyes'][key]*ratio('eyes')**(.52*lr),lower,upper)
    skin=cfg['material']
    sharp=np.clip(ratio('skin','detail'),.87,1.28)
    skin['micro']=np.clip(skin['micro']*sharp**(.82*lr),.56,1.14)
    skin['normal']=np.clip(skin['normal']*sharp**(.34*lr),.64,1.02)
    skin['roughness']=np.clip(skin['roughness']*sharp**(.08*lr),.91,1.035)
    return dict(fibres=old,eyes=cfg['eyes'],frame=cfg['glasses'],tissue=skin)


def refine_local(anchor,trial,tag='photo',opt=None):
    from .feedback import stop_reason,update_search,improved
    opt=opt or read(ROOT/'configs/polish.json')['local']
    state=dict(rounds=[],best=None,stalled=0,rejected=0,elapsed_s=0.,limits=opt)
    update_search(state,anchor.name,read(anchor/'metrics.json'),0.,opt)
    while not stop_reason(state,opt):
        i=len(state['rounds'])-1
        parent=WORK/state['best']
        def step(old,folder,cfg,view):
            """Registered colour and camera response fit with region-specific material updates."""
            strength=(.95**i)*(.48**state['rejected'])
            change=update_pixels(old,folder,cfg,view,opt,i,strength,anchor)
            if not opt.get('freeze_materials',False):
                change['settings']=steer_material(cfg,read(old/'metrics.json'),i,strength)
            return change
        def criterion(old,new,a,b):
            return improved(a,b),dict(previous=a['loss'],current=b['loss'])
        label=f'{tag}_{i+1:02d}'
        trial(parent,label,step,criterion)
        pre=read(WORK/label/'changes.json')
        row=update_search(state,label,read(WORK/label/'metrics.json'),pre['result']['elapsed_s'],opt)
        state['reason']=stop_reason(state,opt)
        write(WORK/(tag+'_search.json'),state)
    return WORK/state['best']
