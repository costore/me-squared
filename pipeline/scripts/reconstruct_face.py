"""Perspective bundle fit of a shared scan-trained shape to local neural observations."""
from dataclasses import dataclass
import numpy as np
import cv2 as cv
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .common import CONFIG, CP, REPORT, write, read
from .face_model import load
from .camera import Camera, pose_from_points
from .analyze_photos import selected

FIT = CONFIG['fit']
# Nearest MediaPipe observations corresponding to Multi-PIE semantics.
M68 = [127,234,93,132,172,150,176,148,152,377,400,379,397,361,323,454,356,
       46,53,52,65,55,285,295,282,283,276,168,197,5,4,98,97,2,326,327,
       33,160,158,133,153,144,362,385,387,263,373,380,
       61,40,37,0,267,270,291,321,314,17,84,91,78,81,13,311,308,402,14,178]
EXP = ['eyeBlink_L','eyeBlink_R','eyeSquint_L','eyeSquint_R',
       'eyeLookDown_L','eyeLookDown_R','jawOpen','mouthPucker','mouthSmile_L',
       'mouthSmile_R','browDown_L','browDown_R','browInnerUp_L','browInnerUp_R']


@dataclass
class FitView:
    camera: Camera
    ids: np.ndarray
    target: np.ndarray
    weights: np.ndarray
    expression_prior: np.ndarray


@dataclass
class Result:
    identity: np.ndarray
    cameras: list
    expressions: np.ndarray


def observation(view,model,keys=EXP):
    pts, row, ann = view['pts'], view['row'], view['ann']
    xy = pts[M68,:2].copy()
    xy[17:27] = .5*(xy[17:27]+pts[[70,63,105,66,107,336,296,334,293,300],:2])
    xy[30] = (pts[4,:2]+pts[1,:2])*.5
    for k,point in ann.get('landmark_corrections',{}).items():
        xy[int(k)] = point
    weights = np.ones(xy.shape)
    weights[:17] = [.35,.16]
    weights[8] = [.55,.84]
    weights[17:27] = [.28,.46]
    weights[27:31] = [.72,.50]
    weights[31:36] = [.62,.71]
    weights[[37,38,40,41,43,44,46,47]] = [.42,1.32]
    weights[48:60] = [.60,.88]
    weights[60:68] = [.42,1.16]
    ids = np.r_[model.land,[4852,5311,4856,5315,4554]]
    extra = pts[[129,358,235,455,19],:2]
    if 'alar' in ann:
        extra = np.array(ann['alar'])[[2,12,3,11,6]].astype(float)
        extra[0] += [1,-5]
        extra[1] -= [1,5]
        extra[-1] = [665,997]
    xy=np.vstack([xy,extra])
    weights = np.vstack([weights, [[1,.48],[1,.48],[.65,.4],[.65,.4],[.45,.66]]])
    # Reduce invisible, unstable contour constraints as the face turns away.
    yaw = row['yaw_deg']
    if abs(yaw) > 18:
        far = (model.v[ids,0]*yaw > 0)
        weights[far] *= np.clip(1.-(abs(yaw)-18)/65, .10, 1.)
        weights[:17] *= .23
    w,h = row['width'], row['height']
    f35 = row['exif'].get('equiv35_mm',0)
    f = f35/43.267*np.hypot(w,h) if f35 else max(w,h)*FIT['focal_over_long_edge']
    guess = Rotation.from_euler('xyz',[row[k+'_deg'] for k in ('pitch','yaw','roll')],
                                degrees=True).as_rotvec()
    cam = pose_from_points(model.v[ids],xy,w,h,f,weights,guess,.018)
    # Reset the weak focal prior for subsequent bundle adjustment.
    cam = Camera(w,h,np.r_[cam.p[:6],f])
    coeff=[]
    for name in keys:
        mpkey = name.replace('_L','Left').replace('_R','Right')
        factor = .36 if 'eyeLook' in name or 'eyeBlink' in name else .48
        coeff.append(row['blendshapes'].get(mpkey,0.)*factor)
    return FitView(cam,ids,xy,weights,np.array(coeff))


def solve(model, views, count, keys, prior, initial=None):
    """Robust reprojection + Gaussian PCA, expression and focal priors.

    Analytic block Jacobian. Cameras and expressions are independent per input.
    """
    dim = len(keys)
    width = 7+dim
    total = count+width*len(views)
    priors = np.r_[np.zeros(count),np.concatenate(
        [np.r_[o.camera.p,o.expression_prior] for o in views])]
    x0 = priors.copy()
    if initial:
        x0[:count]=initial.identity
        for k,(cam,ex) in enumerate(zip(initial.cameras,initial.expressions)):
            x0[count+k*width:count+(k+1)*width] = np.r_[cam.p,ex]
    lo,hi = np.full(total,-4.3),np.full(total,4.3)
    obs=[]
    for k,o in enumerate(views):
        a = count+width*k
        edge = max(o.camera.w,o.camera.h)
        lo[a:a+width]=np.r_[[-1.4,-2,-1.4,-800,-800,159,edge*.4],np.zeros(dim)]
        hi[a:a+width]=np.r_[[1.4,2,1.4,800,800,6000,edge*5],np.full(dim,.92)]
        obs.append((a,o,model.v[o.ids],np.concatenate(
            [model.modes[:count,o.ids],np.array([model.expr[n][o.ids] for n in keys])],axis=0)
            .astype(float), np.r_[0:count,a+7:a+width]))
    def energy(x,jac=False):
        rows=[]
        for a,o,neutral,basis,coeff in obs:
            cam = Camera(o.camera.w,o.camera.h,x[a:a+7])
            v = neutral + np.einsum('i,ijk->jk',x[coeff],basis)
            q = v@cam.r.T+cam.t
            d = -q[:,2]
            xy = cam.project(v)
            size = 1707 / max(cam.w,cam.h)
            wgt = o.weights*size
            error = (xy-o.target)*wgt
            if jac:
                # dy/dq in camera coordinates; convert all blocks by chain rule
                dq = np.zeros((len(q),2,3))
                dq[:,0,0]=cam.f/d
                dq[:,1,1]=-cam.f/d
                dq[:,:,2]=(xy-cam.center)/d[:,None]
                g=np.zeros((len(v),2,total))
                g[:,:,coeff] = np.einsum('nij,knj->nik',dq@cam.r,basis)
                dr=cv.Rodrigues(cam.p[:3])[1].reshape(3,3,3)
                g[:,:,a:a+3]=np.einsum('nij,kjl,nl->nik',dq,dr,v)
                g[:,:,a+3:a+6]=dq*[1.,1.,-1.]
                g[:,:,a+6]=(xy-cam.center)/cam.f
                g *= (wgt/np.sqrt(1+(error/24)**2))[:,:,None]
                rows.append(g.reshape(-1,total))
            else:
                rows.append((24*np.arcsinh(error/24)).ravel())
        reg = np.full(total,prior,dtype=float)
        for a,o,*_ in obs:
            reg[a:a+7]=[3.,3.,3.,0,0,0,18./(FIT['sigma_log_focal']*x[a+6])]
            reg[a+7:a+width]=prior*4.
        if jac:
            rows.append(np.diag(reg))
        else:
            p=(x-priors)*reg
            for a,o,*_ in obs:
                p[a+6] = 18.*np.log(x[a+6]/priors[a+6])/FIT['sigma_log_focal']
            rows.append(p)
        return np.concatenate(rows,axis=0)
    # Scale the log(f) prior in units of pixels as well.
    for a,o,*_ in obs:
        if not np.isfinite(o.target).all():
            raise ValueError('Non-finite observations')
    result=least_squares(energy,np.clip(x0,lo,hi),jac=lambda x:energy(x,True),
                         bounds=(lo,hi),x_scale='jac',ftol=1e-8,xtol=1e-8,max_nfev=60)
    if not np.isfinite(result.cost):
        raise RuntimeError(result.message)
    x=result.x
    return Result(x[:count],[Camera(o.camera.w,o.camera.h,x[a:a+7]) for a,o,*_ in obs],
                  np.array([x[a+7:a+width] for a,*_ in obs]))


def support(model,v,cam,view,count=80):
    """Correspondence of support lines, not fixed jaw indices.

    For a frontal view the visible head outline is isolated from background
    and the ear helix, neck and short hair are not treated as cranial bone.
    """
    idx=np.arange(11248)
    x,y,z=model.v[:11248].T
    ok = ((idx<6706)&(y>-81)&((z>66)|(y>-56)))|((idx>=8158)&(y>17))
    ids=idx[ok]
    points=cam.project(v[ids])
    if 'outline' in view['ann']:
        shape=np.array(view['ann']['outline'])
    else:
        seg = view['seg']
        mask=np.isin(seg,[1,3,5]).astype('uint8')
        contours,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        shape = max(contours,key=cv.contourArea).reshape(-1,2)
    angles = np.arange(count)*np.pi*2./count
    normals = np.stack([np.cos(angles),np.sin(angles)],axis=1)
    dots=points@normals.T
    ix=dots.argmax(0)
    diff=(shape@normals.T).max(0)-dots.max(0)
    target=points[ix]+normals*diff[:,None]
    return ids[ix],target,normals,diff


def contour_fit(model,data,obs,initial):
    result=initial
    for step in range(6):
        neutral=model.reconstruct(result.identity)
        augmented=[]
        for view,o,c,e in zip(data,obs,result.cameras,result.expressions):
            if abs(view['row']['yaw_deg'])>24:
                augmented.append(o)
                continue
            v=neutral+model.expression(EXP,e)
            ids,xy,normals,err=support(model,v,c,view,56)
            # Nearest support correspondences converge iteratively. Dampen
            # tangential motion and allow for uncertainty at the jaw/neck.
            w=.45 if 'outline' in view['ann'] else .22
            ws=w*(.15+.85*abs(normals))
            ws[normals[:,1]>.4]*=.85
            if 'ear_bounds' in view['ann']:
                ears=np.arange(6706,8158)
                exy=c.project(v[ears])
                for sign,point in zip((-1,1),view['ann']['ear_bounds']):
                    j=(sign*exy[:,0]-.0015*(exy[:,1]-point[1])**2).argmax()
                    ids=np.r_[ids,ears[j]]
                    xy=np.vstack([xy,point])
                    ws=np.vstack([ws,[.88,.29]])
            augmented.append(FitView(o.camera,np.r_[o.ids,ids],np.vstack([o.target,xy]),
                                     np.vstack([o.weights,ws]),o.expression_prior))
        result=solve(model,augmented,len(initial.identity),EXP,FIT['pca_weight_px'],result)
    return result


def mesh_metrics(model,v,cam,view,o):
    xy=cam.project(v)
    errs=np.linalg.norm(xy[o.ids]-o.target,axis=-1)
    out = {}
    for name,start,end in [('jaw_fixed',0,17),('brows',17,27),('nose',27,36),
                           ('eyes',36,48),('lips',48,68),('alar',68,72),('features',27,73)]:
        out[name+'_mean_px']=float(errs[start:end].mean())
    if abs(view['row']['yaw_deg'])<24:
        _,_,_,diff=support(model,v,cam,view,144)
        out.update(contour_mae_px=np.mean(abs(diff)),contour_p95_px=np.percentile(abs(diff),95),
                   crown_y_px=xy[:,1].min())
    out['mean_all_px']=float(errs.mean())
    return out


def plot_fit(path,model,v,cam,view,o):
    from .raster import rasterize,interpolate
    from .face_model import normals
    from PIL import Image
    xy=cam.project(v)
    tri=model.triangles()
    zbr,face,bary=rasterize(xy,tri,cam.depth(v),cam.w,cam.h,True)
    norm=interpolate(normals(v,tri)@cam.r.T,tri,face,bary)
    shade=np.clip(norm@np.array([-.4,.57,.61]),0,1)
    shade[face<0]=0.
    gray=np.repeat((53+shade*184).astype('uint8')[:,:,None],3,axis=2)
    overlay=view['rgb'].copy()
    overlay[face>=0]=cv.addWeighted(view['rgb'],.6,gray,.4,0)[face>=0]
    contours,_=cv.findContours((face>=0).astype('uint8'),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(overlay,contours,-1,(53,232,220),2,cv.LINE_AA)
    for a,b in zip(np.rint(xy[o.ids]).astype('int32'),o.target.astype('int32')):
        cv.line(overlay,a,b,(255,193,60),1,cv.LINE_AA)
        cv.circle(overlay,a,3,(30,240,197),-1,cv.LINE_AA)
        cv.circle(overlay,b,3,(255,102,78),1,cv.LINE_AA)
    Image.fromarray(overlay).save(path)


def save_fit(path,model,data,obs,fit,neutral,record):
    path.mkdir(parents=True,exist_ok=True)
    metrics=[]
    photo=[]
    for i,(view,o,cam,e) in enumerate(zip(data,obs,fit.cameras,fit.expressions)):
        v=neutral+model.expression(EXP,e)
        photo.append(v)
        metrics.append(mesh_metrics(model,v,cam,view,o))
        plot_fit(path/f'overlay_{i}.png',model,v,cam,view,o)
    np.savez(path/'geometry.npz',neutral=neutral,posed=np.array(photo),
             identity=fit.identity,expressions=fit.expressions)
    write(path/'fit.json',dict(cameras=[c.to_dict() for c in fit.cameras],
                inputs=[v['row']['file'] for v in data],landmark_source='MediaPipe + local annotations',
                identity=fit.identity,expression_keys=EXP,expressions=fit.expressions,
                metrics=metrics,changes=record))
    print(path.name,metrics, 'camera',fit.cameras[0].p,flush=True)
    if not np.isfinite(photo).all() or len(neutral)!=26719:
        raise ValueError("Invalid geometry")


def restore(path):
    report=read(path/'fit.json')
    basis=np.load(path/'geometry.npz')
    return Result(basis['identity'],[Camera.from_dict(d) for d in report['cameras']],
                  basis['expressions']),basis['neutral'],basis['posed']


def main():
    model=load()
    data=selected()
    obs=[observation(o,model) for o in data]
    result=solve(model,obs,FIT['pca_modes'],EXP,FIT['pca_weight_px'])
    save_fit(CP/'01_pca',model,data,obs,result,model.reconstruct(result.identity),
             'Joint perspective fit with 100 scan PCA modes, regularized expressions and measured landmarks.')


if __name__=='__main__':
    main()
