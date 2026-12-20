"""Fit local scalp hair orientation and coverage from the difference between two measured line fields."""
import cv2 as cv
import numpy as np
from .common import CP,ROOT,read,digest
from .regions import blur,smooth,masks,inflate
from .raster import sample
from .strand_fit import detect_axis
from .hair_density import optical_depth


def change_angle(current,target):
    a,b=np.moveaxis(current,-1,0)
    u,v=np.moveaxis(target,-1,0)
    confidence=np.sqrt(np.hypot(a,b)*np.hypot(u,v))
    return .5*np.arctan2(a*v-b*u,a*u+b*v),np.clip(confidence,0.,1.)


def rotate(p,cam,angles):
    xy=cam.project(p)
    x,y=np.moveaxis(xy-xy[:,:1],-1,0)
    s,c=np.sin(angles)[:,None],np.cos(angles)[:,None]
    q=np.stack([c*x-s*y,s*x+c*y],2)+xy[:,:1]
    new=cam.unproject(q,cam.depth(p))
    new[:,0]=p[:,0]
    return new.astype(p.dtype)


def pooled(image,weight,px):
    """Collect orientation using pixel contrast inside the scalp only."""
    im=blur(image,.52*px)
    gx=cv.Sobel(im,cv.CV_32F,1,0)
    gy=cv.Sobel(im,cv.CV_32F,0,1)
    length=np.hypot(gx,gy)
    influence=weight/np.maximum(length,.19)
    # Clamped energy stops the silhouette of the scalp from setting fibre directions.
    amount=blur(influence*length**2,8.1*px)
    x=blur(influence*(gy**2-gx**2),8.1*px)
    y=blur(-2.*influence*gy*gx,8.1*px)
    return np.stack((x,y),2)*weight[:,:,None]/np.maximum(.007,amount[:,:,None])


def required(target,current,skin,active,px):
    a=optical_depth(skin,current,.034)
    b=optical_depth(skin,target,.034)
    result=np.ones_like(current)
    for weight,size in [(.39,4.1),(.61,12.35)]:
        measure=blur(a*active,size*px)
        goal=blur(b*active,size*px)
        ratio=(goal+.092)/(measure+.092)
        gain=np.clip(ratio,.55,1.47)-1.
        result+=active*weight*gain*smooth((measure-.009)/.24)
    return result


def region(view):
    from .evaluate import sample_regions
    px=view['row']['face_width_px']/710.
    m=masks(view)['scalp']
    subject=np.isin(view['seg'],[1,3]).astype('f')
    guard=smooth((blur(subject,3.81*px)-.532)/.437)
    forehead=blur(inflate(m,11.5*px),4.2*px)
    weight=guard*forehead
    return px,weight


def alignment(src,current,mask,px):
    cur=pooled(current,mask,px)
    goal=pooled(src,mask,px)
    turn,response=change_angle(cur,goal)
    return turn,response,cur,goal


def coefficients(points,cam,depth,weight,turn,response,ratio,src,current,px,opt,rng):
    q=cam.project(points)
    x0=q[:,0]
    delta=sample(depth,x0)-cam.depth(points[:,0])
    face=smooth((1.52-abs(delta))/1.06)
    center=q.mean(1)
    # The separation observed at the sagittal silhouette has the least depth support.
    # Do not modify a hidden shaft just because it projects onto the same image pixel.
    visible=sample(weight,center)*face
    orientation=sample(turn,center)
    confidence=sample(response,center)
    clamp=np.deg2rad(opt['max_bend_degrees'])
    correction=opt['tilt_gain']*np.clip(orientation,-clamp,clamp)*smooth((confidence-.14)/.37)
    noise=np.deg2rad(opt['tip_scatter_deg'])*np.clip(rng.normal(size=len(points)),-2.,2.)
    tilt=(correction+noise)*visible
    # Relative growth is regularized by local contrast, not only mean albedo.
    def contrast(image):
        return np.sqrt(blur((image-blur(image,1.67*px))**2,8.6*px))
    measured,desired=map(contrast,[current,src])
    gain=np.clip((desired+.017)/(measured+.017),.69,1.37)
    amount=sample(ratio,center)
    coherence=sample(gain,center)
    width=1.+visible*(opt['correction']*(amount-1.)+.26*(coherence-1.))
    width=np.clip(width,.62,1.34)
    # Moderately depigment dark tips where diffuse skylight in the portrait is neutral.
    # Vary levels between individual strands, and fade to the prior on the back.
    broad=sample(blur(src-current,10.9*px),center)
    strength=visible*np.clip(.26+4.6*broad,.045,1.)
    pigment=opt['pale_limit']*strength*np.minimum(1.85,rng.weibull(.917,len(points)))
    return tilt,width,pigment,visible


def proposal(parent,folder,cfg,view):
    """Correct local growth using the observed line field minus rendered line field. Fit visible cut width using a second hair-free exposure. Preserve roots and occluded geometry."""
    from .whisker import signals
    from .lash_fit import revise
    from .anchor import seat,Contact
    from .hair_density import geometry
    from .runtime import blender
    from .generate_textures import png
    cv.setNumThreads(6)
    settings=read(ROOT/'configs/shear.json')
    opt=settings['scalp']
    rng=np.random.default_rng(settings['seed'])
    path=folder/'isolated.png'
    if not path.is_file():
        blender('scalp control','probe_fibres',path,'scalp',file=parent/'portrait.blend',log=folder/'isolation.log')
    src,current,skin=signals(view,parent,path)
    cam,depth,normals=geometry(parent)
    px,weight=region(view)
    turn,response=alignment(src,current,weight,px)[:2]
    ratio=required(src,current,skin,weight,px)
    png(folder/'change.png',np.dstack([np.abs(turn)*response*2.3,response,.5+(ratio-1.)*1.117]))
    def apply(key,p,r):
        if key!='scalp':
            return p,r,None
        tilt,width,pigment,visible=coefficients(p,cam,depth,weight,turn,response,ratio,src,current,px,opt,rng)
        v=rotate(p,cam,tilt)
        contact=Contact.surface(CP/cfg['material']['bake_dir'])
        v,info=seat(v,contact,*read(ROOT/'configs/anchor.json')['scalp'],4)
        if info['after']['unattached'] or info['after']['submerged_tips']:
            raise ValueError('Invalid contact at buzz cut')
        r=np.minimum(r*width[:,None],opt['clamp_radius_mm'])
        field=folder/'pigment.npy'
        np.save(field,pigment.astype('f'))
        cfg['optical_scene'].setdefault('filament',{})['scalp']=dict(
                file=field.relative_to(CP).as_posix(),sha=digest(field),scatter=opt['indirect'],
                pigment=opt['fiber_tint'],roughness=opt['surface_roughness'])
        seen=visible>.52
        return v,r,dict(contact=info,visible=len(tilt[seen]),max_root_drift_mm=np.linalg.norm(v[:,0]-p[:,0],axis=-1).max(),
             rotation_degree_percentiles=np.percentile(np.rad2deg(tilt[seen]),[1,10,50,90,99]),
             radius_ratio=np.percentile(width[seen],[5,50,95]),pigment=np.percentile(pigment[seen],[10,50,90,99]))
    stats=revise(parent,folder,cfg,apply)
    cfg['quality']=opt['samples']
    cfg['groom']['specular']['scalp']=opt['specular']
    cfg['groom']['scalp_brightness']=opt['brightness']
    return dict(**stats,options=opt)


def orientation_score(reference,current,weight,px):
    from .filament_fit import compare
    turn,response,observed,desired=alignment(reference,current,weight,px)
    w=weight*smooth((response-.14)/.37)
    mean=np.sum(w*abs(turn))/max(.01,w.sum())
    structural=compare(reference,current,weight>.73,px)
    error=np.linalg.norm(desired-observed,axis=-1)
    field=np.sum(error*weight)/weight.sum()
    return dict(mae_deg=np.rad2deg(mean),cost=structural['cost']+1.04*field+.85*mean,
                field=field,contrast=structural)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .whisker import signals
    view=selected()[0]
    px,weight=region(view)
    src,previous,_=signals(view,parent,folder/'isolated.png')
    _,new,_=signals(view,folder,folder/'isolated.png')
    compare=[orientation_score(src,img,weight,px) for img in (previous,new)]
    extra=consistency(parent,folder,before,after,['hair'])
    score=np.array([i['cost'] for i in compare])+extra['regional'][:,0]*1.72
    return score[1]<score[0],dict(scores=score,measured=compare,**extra)
