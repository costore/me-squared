"""Radiance-guided relief refinement along fixed perspective rays.

The Jacobian approximates only direct diffuse radiance. Steps are evaluated
with the full Cycles transport, including scattering, glasses and hair.
"""
import numpy as np
import cv2 as cv
from scipy import sparse
from scipy.sparse.linalg import spsolve
from .common import ROOT,CP,read,write
from .groom import unit
from .regions import smooth,linear,masks,safe_skin,blur,inflate
from .reconstruct_face import restore
from .face_model import triangulate
from .generate_textures import png,load_level
from .feedback import load_rgb
from .raster import rasterize,sample
from .bake import recompute,check_normals
from .reflectance import protected


def light_jacobian(v,q,cam,lights,flux,ambient,softness):
    """Derivative of log irradiance with respect to per-vertex camera depth."""
    p=v.astype('d')
    d=(p-cam.origin)/cam.depth(p)[:,None]
    a,b,c,e=q.T
    u=p[c]-p[a]
    w=p[e]-p[b]
    n=np.cross(u,w)
    length=np.maximum(np.linalg.norm(n,axis=1),1.e-9)
    n=n/length[:,None]
    incoming=unit(lights)
    dots=n@incoming.T
    radius=np.sqrt(dots**2+softness[None,:]**2)
    positive=.5*(dots+radius)
    irr=np.maximum(1.e-6,positive@flux+ambient)
    dn=(.5*(1.+dots/radius)*flux[None,:])@incoming
    dcross=(dn-n*(dn*n).sum(1)[:,None])/(length*irr)[:,None]
    cross=np.stack([-np.cross(d[a],w),-np.cross(u,d[b]),np.cross(d[c],w),np.cross(u,d[e])],1)
    values=(cross*dcross[:,None,:]).sum(2)
    J=sparse.coo_matrix((values.ravel(),(np.repeat(np.arange(len(q)),4),q.ravel())),
                        shape=(len(q),len(v))).tocsr()
    return np.log(irr),J


def solve(v,q,cam,weight,residual,jacobian,options):
    weight=np.clip(np.asarray(weight,float),0.,1.)
    free=weight>.014
    ids=np.flatnonzero(free)
    if len(ids)<60:
        raise ValueError('Insufficient visible vertices for the photometric solve')
    J=jacobian[:,free]
    visible=weight[q].mean(1)
    edges=np.column_stack((q.ravel(),np.roll(q,-1,axis=1).ravel()))
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    edges=edges[free[edges].any(axis=1)]
    incidence=sparse.coo_matrix((np.tile([1.,-1.],len(edges)),
              (np.repeat(np.arange(len(edges)),2),edges.ravel())),shape=(len(edges),len(v))).tocsr()
    length=np.linalg.norm(v[edges[:,1]]-v[edges[:,0]],axis=1)
    incidence=sparse.diags(1./np.clip(length,.36,4.0))@incidence
    E=incidence[:,free]
    L=(incidence.T@incidence)[:,free]
    stiffness=options['stiffness']+.65*(1.-weight[free])**2
    regularizer=(sparse.diags(stiffness**2)+options['smoothing']**2*(L.T@L)
                 +options['rigidity']**2*(E.T@E))
    robust=1.
    for _ in range(4):
        confidence=visible*robust
        D=sparse.diags(confidence)
        lhs=J.T@D@J+regularizer
        z=spsolve(lhs.tocsc(),J.T@(residual*confidence))
        diff=J@z-residual
        robust=1./(1.+(diff/.21)**2)
    if not np.isfinite(z).all():
        raise ValueError('Divergent relief estimate')
    z=options['max_mm']*np.tanh(z*options['gain']/options['max_mm'])
    amp=np.zeros(len(v))
    amp[free]=z
    candidate=cam.unproject(cam.project(v),cam.depth(v)+amp)
    move=np.linalg.norm(candidate-v,axis=1)
    def rms(field):
        return np.sqrt(np.average(field**2,weights=visible))
    return candidate,dict(initial_rms_log_intensity=rms(residual),fitted_rms_log_intensity=rms(J@z-residual),
                free_vertices=len(ids),max_displacement_mm=move.max(),
                active_rms_mm=np.sqrt(np.mean(move[free]**2)),
                projection_error_px=np.max(abs(cam.project(candidate)-cam.project(v))))


def irradiance_sources(cfg):
    direction=[]
    flux=[]
    softness=[]
    ambient=0.
    def y(c):
        return np.dot(c,[.2126,.7152,.0722])
    for light in cfg['light']['calibrated']:
        output=y(light['color'])*light['energy']
        if light['position'] is None:
            ambient+=output
            continue
        x,f,h=np.array(light['position'])-np.array(light['target'])
        vec=np.array([x,h,-f])
        distance=np.linalg.norm(vec)
        flux.append(output/((np.pi*distance)**2))
        direction.append(vec/distance)
        softness.append(np.clip(.376*light['diameter']/distance+.05,.069,.56))
    if not len(direction):
        raise ValueError('No fitted direct illumination')
    return np.array(direction),np.array(flux),ambient+.043*sum(flux),np.array(softness)


def kernel(view,folder,options):
    """Observed discrepancy in a band that the editable head can reproduce."""
    size=view['rgb'].shape[1::-1]
    current=load_rgb(folder/'matched.png',size)
    reference=view['rgb'].astype('f')/255.
    gamma=read(folder/'params.json')['camera'].get('gamma',1.)
    def y(rgb):
        return linear(rgb**gamma)@np.array([.222,.69,.088],'f')
    log=np.log(y(reference)+.016)-np.log(y(current)+.016)
    px=view['row']['face_width_px']/710.
    ms=masks(view)
    forbid=np.maximum.reduce([ms[k] for k in ('eyes','frame','lip','nostrils','brow','scalp')])
    support=(1.-inflate(forbid,4.*px))*ms['skin']*(1.-protected(view))
    support=blur(support,2.9*px)
    # Use a robust local average. A global gain belongs to the illuminant solve.
    log-=np.median(log[support>.63])
    clip=options['max_log_change']
    signal=clip*np.tanh(log/clip)
    def band(scale):
        w=blur(support,scale*px)
        return blur(signal*support,scale*px)/np.maximum(.142,w)
    return band(options['medium_scale'])-(1.-options['broad_weight'])*band(options['wide_scale']),support


def active_surface(v,q,cam,support):
    n=recompute(v,q)
    xy=cam.project(v)
    depth=cam.depth(v)
    z,_,_=rasterize(xy,triangulate(q[:11144*4]),depth,cam.w,cam.h,True)
    view=(n*unit(cam.origin-v)).sum(1)
    keep=smooth((view-.30)/.38)*smooth((1.13-abs(sample(z,xy)-depth))/1.04)
    x,y,f=v.T
    keep*=smooth((f-47.)/33.)*smooth((69.-abs(x))/21.)
    keep*=smooth((109.-y)/21.)*smooth((y+68.)/17.)
    # Lock glabella and philtrum only at hard contacts. Thin lids and mouth
    # margins must not open when the camera sees a dark intermittent edge.
    lip=smooth((32.-abs(x))/8.)*smooth((13.-abs(y+28.))/4.)
    eye=smooth((20.-abs(abs(x)-32.))/5.)*smooth((7.-abs(y-34.))/3.)
    nares=smooth((13.-abs(abs(x)-12.))/6.)*smooth((8.-abs(y+1.))/3.)
    keep*=(1.-lip)*(1.-eye)*(1.-nares)
    stubble=np.exp(-((y+23.)/16.)**2-(x/37.)**4)
    return np.clip(keep*sample(support,xy)*(1.-.56*stubble),0.,1.)


def predict(parent,folder,cfg,view,opt):
    v,_,q,_=load_level(0,1)
    v=v+np.load(parent/'delta.npy')
    cam=restore(CP/'03_relief')[0].cameras[0]
    discrepancy,trust=kernel(view,parent,opt)
    weight=active_surface(v,q,cam,trust)
    inp=v.astype(float)
    exterior=q[:11144*4]
    target=sample(discrepancy,cam.project(inp[exterior].mean(1)))
    _,J=light_jacobian(inp,exterior,cam,*irradiance_sources(cfg))
    revised,stats=solve(inp,exterior,cam,weight,target,J,opt)
    moved=(revised-v).astype('f')
    fraction=1.
    while fraction>.03 and check_normals(v,v+moved*fraction,q):
        fraction*=.71
    if fraction<.03:
        raise ValueError('Cannot find a foldover-free step')
    updated=v+moved*fraction
    stats.update(step=fraction,options=opt)
    # Compare integrated normals against the independent image estimate where supported.
    if read(CP/'12_normals/validation.json').get('compatible',False):
        from .normal_prior import angles
        with np.load(CP/'12_normals/integrated.npz') as data:
            reliability=data['weight']
            guess=data['camera_normals']@cam.r
        def angle(shape):
            n=recompute(shape,q)
            return np.average(angles(n,guess),weights=np.minimum(reliability,weight))
        stats.update(angle_before_deg=angle(v),angle_after_deg=angle(updated))
    png(folder/'discrepancy.png',.5+.6*discrepancy*trust,16)
    np.savez(folder/'correction.npz',adjustment=updated-v,support=weight)
    return updated,stats


def proposal(parent,folder,cfg,view):
    """Refine nasolabial volume, orbital folds, forehead and chin using the directional light Jacobian of registered quads."""
    from .advanced import register
    opt=read(ROOT/'configs/restoration.json')['relief']
    candidate,stats=predict(parent,folder,cfg,view,opt)
    stats.update(sculpt=register(parent,folder,cfg,candidate))
    return stats


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    update=read(folder/'changes.json')['updates']
    def rms(p):
        log,active=kernel(view,p,update['options'])
        return np.sqrt(np.average(log**2,weights=active))
    a,b=rms(parent),rms(folder)
    return b<a and update.get('angle_after_deg',0)<update.get('angle_before_deg',0)+1.4,dict(
        initial_log_residual=a,actual_log_residual=b,frac_reduction=1.-b/a)
