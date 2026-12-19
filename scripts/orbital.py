"""Continue depth *corrections* across glasses without flattening anatomical geometry."""
import cv2 as cv
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from .common import ROOT,CP,read,write,digest
from .regions import masks,inflate,blur,smooth
from .nasal import cotangent,register_surface
from .feedback import WORK
from .bake import check_normals
from .generate_textures import load_level,png
from .face_model import triangulate
from .raster import rasterize,sample,interpolate
from .reflectance import protected
from .reconstruct_face import restore

OPT=read(ROOT/'configs/orbital.json')


def on_rays(v,cam,step):
    return cam.unproject(cam.project(v),cam.depth(v)+step)


def extend(v,q,correction,area,hidden,opt):
    """Screened extension of a scalar depth field using the intrinsic surface metric.

    Solve only in the supported region. The non-planar individual face and
    its landmark offsets stay outside the fairing functional.
    """
    idx=np.flatnonzero(area>.0002)
    if not len(idx):
        return correction.copy(),dict(active=0,peak_mm=0.,bending=[0.,0.])
    L,mass=cotangent(np.asarray(v,'d'),q)
    d=np.asarray(correction,'d')
    confidence=opt['weight_floor']+(1.-np.clip(hidden,0,1))**3
    seam=mass[idx]*(confidence[idx]+((1.-area[idx])/(.013+area[idx]))**2)
    stiffness=sparse.diags(seam)
    M=sparse.diags(1./np.sqrt(mass))@L
    weighted=M[:,idx]
    smooth=M@d
    A=stiffness+opt['smooth_mm4']*(weighted.T@weighted)+opt['strain_mm2']*L[idx][:,idx]
    residual=opt['smooth_mm4']*(weighted.T@smooth)+opt['strain_mm2']*(L@d)[idx]
    change=-sparse.linalg.spsolve(A.tocsc(),residual)
    # A uniform trust step preserves slopes and avoids a clipped plateau.
    change*=min(opt['strength'],opt['peak_mm']/max(1.e-8,abs(change).max()))
    out=d.copy()
    out[idx]+=change
    w=area*(.23+hidden)
    bend=[np.sqrt(np.average((M@f)**2/mass,weights=w)) for f in (d,out)]
    return out,dict(active=len(idx),peak_mm=abs(change).max(),rms_mm=np.mean(change**2)**.5,
                    bending=bend,units='RMS Laplacian of the accumulated depth correction, 1/mm')


def domain(view,cam,v,q,settings):
    points=cam.project(v)
    scale=view['row']['face_width_px']/710.
    ms=masks(view)
    frame=ms['frame']
    d=cv.distanceTransform((frame<.09).astype('uint8'),cv.DIST_L2,5)/scale
    rim=smooth((settings['rim_guard_px']+settings['frame_decay_px']-d)/settings['frame_decay_px'])
    shade=protected(view)
    optical=np.maximum(rim,shade*.97)
    x,y,z=v.T
    ax=abs(x)
    depth,which,bary=rasterize(points,triangulate(q[:11144*4]),cam.depth(v),cam.w,cam.h,True)
    visible=smooth((1.69-abs(cam.depth(v)-sample(depth,points)))/1.27)
    guard=inflate(ms['eyes'],15.3*scale)
    lids=1.-sample(blur(guard,6.4*scale),points)
    reach=(smooth((ax-10.7)/7.7)*smooth((66.-ax)/10.5)*smooth((z-53.)/23.)*
           smooth((y+21.8)/13.2)*smooth((71.-y)/11.2))
    # Keep canthi, eyelid margins and the alar groove where they were fitted.
    orbital=np.hypot((ax-31.)/18.6,(y-33.)/6.9)
    reach*=smooth((orbital-.92)/.56)
    reach*=1.-smooth((26.8-ax)/7.5)*smooth((18.-y)/13.8)
    reach*=lids*visible
    weight=sample(optical,points)
    coarse=sample(blur(optical,22.3*scale),points)
    area=np.clip(reach*smooth((weight+.93*coarse-.064)/.40),0.,1.)
    return area,weight,(which,bary)


def solve(parent,view,opt=OPT,folder=None):
    base,n,q,_=load_level(0,1)
    current=base+np.load(parent/'delta.npy')
    cam=restore(CP/'03_relief')[0].cameras[0]
    area,hidden,(which,bary)=domain(view,cam,current,q,opt)
    correction=cam.depth(current)-cam.depth(base)
    fair,stats=extend(base,q,correction,area,hidden,opt)
    step=fair-correction
    changed=on_rays(current,cam,step).astype(current.dtype)
    changed[step==0]=current[step==0]
    if check_normals(current,changed,q) or check_normals(base,changed,q):
        raise ValueError('Orbital correction failed a normal orientation check')
    report=dict(**stats,peak_screen_px=np.max(np.linalg.norm(cam.project(changed)-cam.project(current),axis=1)),
           moved_sites=int(np.count_nonzero(abs(step)>1.e-4)),depth_unit='mm')
    if folder:
        tri=triangulate(q[:11144*4])
        mapped=interpolate(np.column_stack([area,hidden,step]),tri,which,bary)
        mapped[:,:,2]=.5+.50*mapped[:,:,2]/opt['peak_mm']
        png(folder/'continuation.png',mapped)
        np.savez(folder/'depth.npz',correction=correction,applied=step,area=area,occluded=hidden)
    return base,changed,report


def measure_clearance(high,folder):
    with np.load(folder/'optics.npz') as parts:
        surface=np.load(high/'portrait_sculpt.npy',mmap_mode='r')
        local=surface[(surface[:,1]>-4.)&(surface[:,1]<67.)&(surface[:,2]>78.)]
        points=np.vstack([parts[k].reshape(-1,3) for k in ['rims','shells','bridge']])
        distance=cKDTree(local).query(points,distance_upper_bound=8.,workers=4)[0]
        return min(8.,float(distance.min()))


def proposal(parent,folder,cfg,view):
    """Remove frame-aligned changes in the fitted depth derivative. Minimize bending of the estimated offset field on the face metric, preserving the underlying anatomical folds and each projected point."""
    base,changed,report=solve(parent,view,OPT,folder)
    stats=register_surface(parent,folder,cfg,base,changed,view)
    high=CP/cfg['material']['bake_dir']
    if (folder/'optics.npz').is_file():
        report['minimum_shell_mm']=measure_clearance(high,folder)
        if report['minimum_shell_mm']<OPT['min_lens_mm']:
            raise ValueError('Lens clearance is below the registered limit')
    from .anchor import proposal as seat_groom
    # Folder now has updated bindings and still references the parent strands.
    contact=seat_groom(folder,folder,cfg,view)
    for label,values in contact['diagnostics'].items():
        if values['after']['unattached'] or values['after']['submerged_tips']:
            raise ValueError('Displaced surface lost strand contact at '+label)
    cfg.update(quality=OPT['samples'])
    return dict(**report,settings=OPT,sculpt=stats,root_contact=contact)


def criterion(parent,folder,before,after):
    info=read(folder/'changes.json')['updates']
    a,b=info['bending']
    prev,now=[metric['regions']['periocular']['delta_e76'] for metric in [before,after]]
    return (b<a*.77 and info['peak_screen_px']<.001 and now<prev+.61),dict(
             correction_laplacian=[a,b],periocular_delta_e=[prev,now])
