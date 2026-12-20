"""Recover the wing silhouette from the observed light steps and de-kink the inferred skin."""
import cv2 as cv
import numpy as np
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from .common import CP,ROOT,read,digest
from .anatomy import nasal_measure
from .face_model import triangulate
from .feedback import load_rgb
from .raster import sample
from .regions import smooth
from .generate_textures import load_level
from .reconstruct_face import restore


def cotangent(vertices,q):
    """Return the integrated Laplacian and the lumped vertex area in mm²."""
    f=triangulate(q)
    rows=[]
    cols=[]
    cot=[]
    mass=np.zeros(len(vertices))
    for i in range(3):
        a,b,c=f[:,[i,(i+1)%3,(i+2)%3]].T
        u,v=vertices[b]-vertices[a],vertices[c]-vertices[a]
        cross=np.maximum(1.e-8,np.linalg.norm(np.cross(u,v),axis=-1))
        rows.append(b)
        cols.append(c)
        cot.append(.5*np.sum(u*v,axis=1)/cross)
        np.add.at(mass,a,cross/6.)
    matrix=sparse.coo_matrix((np.concatenate(cot),(np.concatenate(rows),np.concatenate(cols))),
                         shape=(len(mass),len(mass))).tocsr()
    matrix=matrix+matrix.T
    return sparse.diags(matrix.sum(axis=1).A.ravel())-matrix,np.maximum(mass,.0001)


def fair_patch(v,q,weight,scale,limit):
    """Screened biharmonic displacement. Freeze all vertices outside the soft mask."""
    active=np.flatnonzero(weight>.0003)
    if not len(active):
        return v.copy(),dict(peak_mm=0.,bending=[0.,0.],active=0)
    a=v.astype(float)
    L,mass=cotangent(a,q)
    L=sparse.diags(mass**-.5)@L
    local=L[:,active]
    support=np.flatnonzero(local.getnnz(axis=1))
    local=local[support]
    bend=(L@a)[support]
    stiffness=sparse.diags(mass[active]/(weight[active]*scale))
    step=sparse.linalg.spsolve((local.T@local+stiffness).tocsc(),-local.T@bend)
    step*=min(1.,limit/max(1.e-8,np.linalg.norm(step,axis=1).max()))
    shape=a.copy()
    shape[active]+=step
    return shape.astype(v.dtype),dict(active=len(active),peak_mm=np.linalg.norm(step,axis=1).max(),
                bending=[float(np.linalg.norm(x)) for x in (bend,bend+local@step)])


def ridge(img,yy,xx,side,scale):
    """Estimate a subpixel position from the positive inward derivative near the digitised rim."""
    u=np.arange(-16,16.2,.25)
    coords=np.stack([xx[:,None]+side*u*scale,np.broadcast_to(yy[:,None],(len(yy),len(u)))],-1)
    v=sample(cv.GaussianBlur(img.astype('f'),(0,0),1.42*scale),coords)
    g=-np.gradient(v,axis=1)*4.
    weights=np.maximum(g,0.)*np.exp(-.5*(u/8.7)**2)
    peak=weights.argmax(axis=1)
    valid=abs(u[None]-u[peak,None])<=2.35
    trust=(valid*weights)**2
    pos=np.sum(trust*u,axis=1)/np.maximum(trust.sum(axis=1),1.e-8)
    return xx+side*pos*scale,np.max(weights,axis=1)


def survey(view,img):
    scale=view['row']['face_width_px']/710.
    p=np.asarray(view['ann']['alar'],float)
    height=np.mean([np.mean(k,axis=0)[1] for k in view['ann']['nostrils']])
    reference=cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY).astype('f')
    records=[]
    for side in (-1,1):
        arc=p[::-side]
        arc=arc[:np.argmax(arc[:,1]>=height-2.*scale)+2]
        arc=arc[np.r_[True,np.diff(arc[:,1])>0]]
        yy=height+np.arange(-61.,3.)*scale
        xx=PchipInterpolator(arc[:,1],arc[:,0])(yy)
        target,signal=ridge(reference,yy,xx,side,scale)
        observed,confidence=ridge(img,yy,xx,side,scale)
        weight=smooth((signal-1.72)/5.8)*smooth((confidence-.37)/2.05)
        residual=(target-observed)/scale
        records.append(dict(side=side,y=yy,observed=observed,target=target,weight=weight,
          shift_px=residual,mae=np.average(abs(residual),weights=weight+.001)))
    return records


def read_gray(parent,view):
    return cv.cvtColor(load_rgb(parent/'matched.png',view['rgb'].shape[1::-1]),cv.COLOR_RGB2GRAY)*255.


def refine(v,q,view,img,opt,cam):
    scale=view['row']['face_width_px']/710.
    measurements=survey(view,img)
    target=nasal_measure(cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY),view)
    previous=nasal_measure(img,view)
    x,y,z=v.T
    wing=np.exp(-((abs(x)-17.0)/5.8)**4-((y+.12)/7.9)**4)*smooth((z-98.)/8.)
    wing*=smooth((abs(x)-10.)/5.15)
    v0,record=fair_patch(v,q,wing,opt['bending_mm4'],opt['fair_limit_mm'])
    xy=cam.project(v0)
    screen=xy.copy()
    depth=cam.depth(v0)
    options=[]
    for k,item in enumerate(measurements):
        anchor,sigma=target[k]
        center,width=previous[k]
        side=item['side']
        weight=item['weight']
        def low(x):
            return gaussian_filter1d(x,5.4,mode='nearest')
        residual=low(np.clip(item['shift_px'],-11,11)*weight)/np.maximum(low(weight),.6)
        line=np.interp(xy[:,1],item['y'],low(item['observed']))
        correction=np.interp(xy[:,1],item['y'],residual)
        u,w=((xy-center)/scale).T
        reach=smooth((side*x-7.4)/5.)*smooth((z-97.)/7.25)
        # Warp the upper rim while keeping its intersection with the cheek continuous.
        along=(xy[:,1]-item['y'][0])/scale
        near=np.exp(-(((xy[:,0]-line)/scale)/opt['fold_support_px'])**2)
        gate=smooth((along+33)/34)*smooth((68.-along)/14.)*reach*near
        applied=gate*opt['ridge_fraction']*np.clip(correction,-opt['ridge_limit_px'],opt['ridge_limit_px'])
        screen[:,0]+=applied*scale
        # Radial bulge and caudal roll over the tip of the wing. These depths are priors.
        outward=u*side
        crest=np.exp(-((outward-39.)/21.)**2-((w+23.6)/25.)**2)*reach
        heel=np.exp(-((outward-51.)/19.)**2-((w+1.4)/12.)**2)*reach
        depth-=opt['dome_mm']*(crest-.41*heel)
        screen[:,0]-=side*1.26*scale*heel
        screen[:,1]+=.54*scale*heel
        cap=np.clip(sigma/np.maximum(width,.35)-1.,[-.17,-.075],[.11,.108])*opt['width_fraction']
        focus=np.exp(-(u/29.)**4-(w/17.)**2)*smooth((z-100.)/6.)
        screen+=focus[:,None]*(.63*(anchor-center)+(xy-center)*cap)
        options.append(dict(target=anchor,aperture_before=center,stretch=cap,
                            edge_mae_px=item['mae'],peak_shift_normalized_px=np.max(abs(applied))))
    d=cam.unproject(screen,depth)-v
    gain=min(1.,opt['depth_limit_mm']/max(1.e-6,np.linalg.norm(d,axis=1).max()))
    return (v+gain*d).astype('f'),dict(relaxation=record,adjustments=options,
            step=gain,peak_mm=np.linalg.norm(d*gain,axis=1).max())


def register_surface(parent,folder,cfg,v,final,view):
    from .advanced import register
    from .periocular import validate_roots
    from .cast_relief import transfer
    cv.setNumThreads(6)
    register(parent,folder,cfg,final)
    validate_roots(folder,cfg,v,final)
    high=folder/'filtered'
    if not (high/'topology.json').exists() or read(high/'topology.json')['delta_sha']!=digest(folder/'delta.npy'):
        if (high/'registered.npz').is_file():
            (high/'registered.npz').unlink()
        transfer(high,folder/'high',cfg,view,read(ROOT/'configs/detail.json')['relief'])
    stats=read(high/'topology.json')
    if (stats['delta_sha']!=digest(folder/'delta.npy') or stats['non_neighbor_intersections'] or
         stats['triangle_reversals'] or stats['backfacing_normals'] or stats['bake_coverage']<.997):
        raise ValueError('Displaced mesh registration failed')
    cfg['material']['bake_dir']=high.relative_to(CP).as_posix()
    return stats


def proposal(parent,folder,cfg,view):
    """Fit each visible alar rim to the corresponding signed light step. Relax the abrupt change of curvature around each nostril and preserve the asymmetric width."""
    v,_,q,_=load_level(0,1)
    opt=read(ROOT/'configs/nasal.json')
    cam=restore(CP/'03_relief')[0].cameras[0]
    final,result=refine(v+np.load(parent/'delta.npy'),q,view,read_gray(parent,view),opt,cam)
    cfg.update(quality=opt['samples'])
    result['sculpt']=register_surface(parent,folder,cfg,v,final,view)
    return dict(**result,options=opt)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    def report(place):
        img=read_gray(place,view)
        reference=nasal_measure(cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY),view)
        pairs=list(zip(reference,nasal_measure(img,view)))
        return dict(edge_mae=np.mean([m['mae'] for m in survey(view,img)]),
                    aperture_mae=np.mean([np.linalg.norm(a[0]-b[0]) for a,b in pairs]),
                    spread_mae=np.mean([abs(a[1]-b[1]) for a,b in pairs]))
    a,b=report(parent),report(folder)
    ok=b['edge_mae']<a['edge_mae'] and b['spread_mae']<a['spread_mae'] and b['aperture_mae']<a['aperture_mae']+.5
    return bool(ok),dict(prior=a,revised=b)
