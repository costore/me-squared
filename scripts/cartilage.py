"""Transfer inferred auricular folds into the existing quads, preserving observed contours.

The target ear is measured in an oblique local chart. Only the relative surface
variation of the 3D scan enters the solve. No replacement topology or scan colour.
"""
import zipfile
import cv2 as cv
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
from .common import CP,MODELS,ROOT,read,digest
from .bake import recompute,check_normals
from .generate_textures import load_level,png
from .regions import smooth
from .reconstruct_face import restore
from .raster import rasterize,interpolate,sample
from .face_model import triangulate
from .nasal import register_surface,cotangent


def unpack(path,sha):
    if digest(path)!=sha:
        raise ValueError('Unexpected Artec ear checksum')
    with zipfile.ZipFile(path) as archive:
        raw=archive.read('Ear_obj.obj').decode().splitlines()
    v=np.fromstring(' '.join(x[2:] for x in raw if x.startswith('v ')),sep=' ').reshape(-1,3)
    f=np.fromstring(' '.join(x[2:] for x in raw if x.startswith('f ')),sep=' ',dtype=np.int32).reshape(-1,3)-1
    if not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):
        raise ValueError('Invalid ear geometry')
    return v,f


def source(cfg):
    from .bootstrap import fetch
    path=MODELS/'cartilage/ear.zip'
    path.parent.mkdir(exist_ok=True)
    fetch(path,cfg['sha256'],cfg['archive'])
    v,f=unpack(path,cfg['sha256'])
    r=np.array(cfg['orientation']).T@Rotation.from_euler('z',cfg['roll_deg'],degrees=True).as_matrix().T
    u=(v-v.mean(0))@r*cfg['scale']
    u[:,[0,2]]+=u[:,1:2]*np.array(cfg['lateral_shear'])
    return u+cfg['offset_mm'],f


def detail(original,scanned,valid,sigma):
    """Remove the scale and orientation discrepancy before fitting relative relief."""
    y,x=np.mgrid[:len(valid),:valid.shape[1]].astype('f')
    keep=valid>.1
    diff=scanned-original
    design=np.c_[x[keep],y[keep],np.ones(np.sum(keep))]
    base=diff[keep]
    if len(base)<20:
        raise ValueError('Too few overlapping chart samples')
    weight=valid[keep].astype(float)
    for _ in range(4):
        tilt=np.linalg.lstsq(design*weight[:,None],base*weight,rcond=None)[0]
        weight=valid[keep]/np.sqrt(1.+((base-design@tilt)/1.8)**2)
    residual=(diff-(x*tilt[0]+y*tilt[1]+tilt[2])).astype('f')
    blur=lambda a:cv.GaussianBlur(a.astype('f'),(0,0),sigma)
    weight=valid.astype('f')
    broad=blur(np.clip(residual,-3.9,3.9)*weight)/np.maximum(.02,blur(weight))
    return np.where(valid>0,residual-.80*broad,0.)


def integrate(v,q,target,weight,bending,smoothing):
    """Smooth the scalar update in millimetres along the connected topology only."""
    L,area=cotangent(v.astype(float),q)
    active=np.where(weight>.0001)[0]
    H=L[:,active]
    D=sparse.diags(area[active]/weight[active])
    operator=D+smoothing*H[active]+bending*H.T@sparse.diags(1./area)@H
    answer=np.zeros(len(v))
    answer[active]=sparse.linalg.spsolve(operator.tocsc(),target[active]*area[active])
    return answer


def chart(points,tri,rate):
    xy=(points[:,:2]*[1,-1]+[34,44])*rate
    d,idx,bary=rasterize(xy,tri,165-points[:,2],64*rate,74*rate,False)
    return np.where(idx>=0,165.-d,-44.),xy


def chart_weight(x,y):
    # Cartilage only. Exclude the temple, the neck and the attachment ridge.
    u=x-.245*(y-12.)
    return smooth((y+14.)/10.)*smooth((35.-y)/7.5)*smooth((u+18.)/8.)*smooth((13.-u)/5.45)


def map_scan(scan,rate,opt):
    y,x=np.mgrid[:scan.shape[0],:scan.shape[1]].astype('f')
    u=x/rate-34.
    w=44.-y/rate
    su,sv=opt['align_shift_mm']
    # Map the openings together, with diminishing warp towards the outer helix.
    us=su*smooth((9.-u)/19.)
    vs=sv*smooth((31.-w)/20.)+.47*smooth((2.-u)/13.)
    coords=np.stack([x+us*rate,y-vs*rate],axis=-1)
    return sample(scan,coords)


def objective(depth,reference,weight,rate):
    """Robust RMS of feature-scale slope error on the common, inward chart."""
    def gradients(d):
        clean=cv.GaussianBlur(d,(0,0),rate*.83)
        return np.stack(np.gradient(clean),axis=-1)*rate
    w=cv.erode((weight>.48).astype('f'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*rate+1,)*2))
    g=gradients(depth)-gradients(reference)
    error=np.sqrt(np.minimum(np.sum(g*g,axis=-1),2.65))
    return dict(slope_mae=np.average(error,weights=w),inner_samples=(w>0).sum())


def side_fit(v,q,side,cam,photo,prior,opt):
    rate=opt['grid_per_mm']
    R=Rotation.from_euler('y',opt['axis_deg'],degrees=True).as_matrix().T
    basis=np.array([[0.,0.,side],[0.,1.,0.],[-1.,0.,0.]])@R
    local=(v-[side*71.,0.,0.])@basis
    current,xy=chart(local,triangulate(q),rate)
    scan,tri=prior
    profile,_=chart(scan@R,tri,rate)
    desired=map_scan(profile,rate,opt)
    y,x=np.mgrid[:len(current),:current.shape[1]].astype('f')
    gate=chart_weight(x/rate-34.,44.-y/rate)
    shared=(np.minimum(current,desired)>-10.8)&(np.abs(current-desired)<12.)
    gate*=smooth((cv.distanceTransform(shared.astype('uint8'),cv.DIST_L2,5)/rate-.32)/1.5)
    raw=detail(current,desired,gate,opt['feature_mm']*rate)
    confidence=sample(gate,xy)
    valid=smooth((1.5-abs(sample(current,xy)-local[:,2]))/1.15)
    # Never move the rear surface through the concha or change the photo silhouette.
    visible=smooth((1.33-(cam.depth(v)-sample(photo,cam.project(v))))/1.38)
    angle=smooth(((recompute(v,q)@basis[:,2])-.02)/.46)
    weight=confidence*valid*angle*(1.-visible)*smooth((side*v[:,0]-58)/7.5)
    change=sample(raw,xy)
    target=opt['depth_mm']*np.tanh(change*opt['strength']/opt['depth_mm'])
    delta=integrate(v,q,target,weight,opt['bending_mm4'],opt['smoothing_mm2'])
    start=objective(current,desired,gate,rate)
    adjusted=delta[:,None]*basis[:,2]
    def compare(updated):
        chart2,_=chart((updated-[side*71.,0.,0.])@basis,triangulate(q),rate)
        return objective(chart2,desired,gate,rate)
    report=dict(initial=start,active=int((weight>.0001).sum()),
        max_change_visible_mm=np.max(abs(delta[visible>.92])),p95_mm=np.percentile(abs(delta[weight>.2]),95))
    return adjusted,compare,report,np.stack([current,desired,gate*raw],axis=-1)


def solve(v,rest,q,cam,opt,folder=None):
    cv.setNumThreads(5)
    prior=source(opt['scan'])
    photo,_,_=rasterize(cam.project(v),triangulate(q),cam.depth(v),cam.w,cam.h,True)
    sides=[side_fit(v,q,k,cam,photo,prior,opt) for k in (-1,1)]
    shift=(sides[0][0]+sides[1][0]).astype(v.dtype)
    step=1.
    while check_normals(rest,v+shift*step,q) or check_normals(v,v+shift*step,q):
        step*=.84
        if step<.15:
            raise ValueError('Could not preserve auricle orientation')
    final=(v+shift*step).astype('f')
    results=[]
    for k,(_,compare,stats,field) in enumerate(sides):
        stats.update(candidate=compare(final))
        results.append(stats)
        if folder:
            png(folder/f'cartilage_{k}.png',np.clip(field/[31.,31.,8.]+[.36,.36,.5],0.,1.))
    return final,dict(ears=results,step=step,peak_mm=np.linalg.norm(shift*step,axis=1).max())


def proposal(parent,folder,cfg,view):
    """Transfer relative folds of the Artec 3D ear scan to unobserved pinna regions, constrained by the actual silhouette. Inner ear anatomy is inferred."""
    rest,_,q,_=load_level(0,1)
    v=rest+np.load(parent/'delta.npy')
    opt=read(ROOT/'configs/cartilage.json')
    cam=restore(CP/'03_relief')[0].cameras[0]
    final,results=solve(v,rest,q,cam,opt,folder)
    cfg.update(quality=opt['samples'],auricle_prior=opt['scan']['web'])
    results['sculpt']=register_surface(parent,folder,cfg,rest,final,view)
    return dict(**results,options=opt)


def criterion(parent,folder,before,after):
    stats=read(folder/'changes.json')['updates']['ears']
    comparison=[r['candidate']['slope_mae']/r['initial']['slope_mae'] for r in stats]
    ok=max(comparison)<.975 and max(r['max_change_visible_mm'] for r in stats)<.24
    return ok,dict(inferred_cartilage_slope_ratio=comparison,
              reference='3D prior only. No side photos available to evaluate the actual inner ear.')
