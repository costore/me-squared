"""Perspective normal integration for conservative registered-surface adjustment."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from .bake import recompute
from .common import ROOT,CP,CONFIG,read,write
from .groom import unit


def integrate(v,q,cam,desired,weight,limit):
    """Solve sparse local tangent constraints with unknown movement along each calibrated ray."""
    conf=np.asarray(weight,float)
    active=(conf>.01)&np.isfinite(desired).all(axis=1)
    if not active.any():
        return np.array(v)
    vid=np.flatnonzero(active)
    p=np.asarray(v,dtype=float)
    base=recompute(p,q)
    rays=(p-cam.origin)/cam.depth(p)[:,None]
    goal=np.where(active[:,None],desired,base)
    edges=np.column_stack([q.ravel(),np.roll(q,-1,axis=1).ravel()])
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    pair=edges[active[edges].any(axis=1)]
    i,j=pair.T
    chord=p[i]-p[j]
    norm=unit(goal[i]+goal[j])
    ref=unit(base[i]+base[j])
    # Only fit the change in normal. Keeping the current discretization
    # error avoids losing the original curvature near nonuniform loops.
    rhs=-np.sum((norm-ref)*chord,axis=1)
    coef=np.column_stack([(norm*rays[i]).sum(1),-(norm*rays[j]).sum(1)])
    confidence=.12+.88*np.minimum(conf[i],conf[j])
    length=np.linalg.norm(chord,axis=1)
    scale=np.sqrt(confidence)/np.clip(length,.32,3.3)
    row=np.repeat(np.arange(len(pair)),2)
    def matrix(values):
        m=sparse.coo_matrix((values.ravel(),(row,pair.ravel())),shape=(len(pair),len(v)))
        return m.tocsr()[:,active]
    one=np.ones(len(pair))
    incidence=matrix(np.column_stack([one,-one]))
    normals=matrix(coef)
    graph=incidence.T@incidence
    stiffness=.022+.185*(1.-conf[active])**2
    smooth=sparse.diags(stiffness**2)+.033*(graph.T@graph)+.031*(incidence.T@incidence)
    robust=np.ones(len(pair))
    for k in range(3):
        factors=scale**2*robust
        W=sparse.diags(factors)
        lhs=normals.T@W@normals+smooth
        sol=spsolve(lhs.tocsc(),normals.T@(rhs*factors))
        residual=np.abs(normals@sol-rhs)
        robust=1./(1.+(residual/(.11+.08*length))**2)
    if not np.isfinite(sol).all():
        raise ValueError('Non-finite normal integration')
    new=p.copy()
    new[vid]+=rays[vid]*(limit*np.tanh(sol/limit))[:,None]
    return new


def calibrate_axes(geometry,network,weights):
    """Match the normal channel convention to the actual rendered head in camera space."""
    good=(weights>.26)&np.isfinite(geometry+network).all(axis=1)
    if good.sum()<200:
        raise ValueError('Too few matched normals in the camera view')
    signs=np.ones(3)
    score=[]
    for i in range(3):
        n=network[good,i]
        g=geometry[good,i]
        if min(np.std(n),np.std(g))<.0005:
            raise ValueError('Normal field lacks directional information')
        corr=np.corrcoef(g,n)[0,1]
        if i<2:
            signs[i]=np.sign(corr)
        else:
            signs[i]=np.sign(np.mean(g)*np.mean(n))
        score.append(float(corr*signs[i]))
    return unit(network*signs),dict(correlations=score,signs=signs,samples=int(good.sum()))


WORK=CP/'12_normals'


def angles(x,y):
    return np.rad2deg(np.arccos(np.clip((unit(x)*unit(y)).sum(1),-1.,1.)))


def domain(view,v,q,n,cam):
    from .raster import rasterize,sample
    from .face_model import triangulate
    from .regions import masks,smooth,safe_skin,inflate,blur
    # Limit interpretation to the visible face. Never integrate a jump at
    # a lens rim, an occluded nostril wall, eyeball, or the lip contact line.
    xy=cam.project(v)
    z,_,_=rasterize(xy,triangulate(q[:11144*4]),cam.depth(v),cam.w,cam.h,True)
    px=view['row']['face_width_px']/710.
    parts=masks(view)
    clear=safe_skin(parts,px)
    guard=np.maximum.reduce([parts[k] for k in ('eyes','frame','nostrils','lip')])
    clear*=1.-blur(inflate(guard,8.*px),4.*px)
    face=sample(clear,xy)*smooth((1.55-abs(sample(z,xy)-cam.depth(v)))/1.5)
    confidence=(n*unit(cam.origin-v)).sum(1)
    x,y,f=v.T
    face*=smooth((confidence-.32)/.40)*smooth((f-53.)/40.)
    face*=smooth((70.-abs(x))/19.)*smooth((104.-y)/24.)
    face*=smooth((y+60.)/28.)
    # Keep all dental contact and the inner lids fixed even when viewed
    # through a translucent accessory or at a grazing angle.
    face*=1.-smooth((32.-abs(x))/10.)*smooth((-y-4.)/10.)
    face*=1.-smooth((24.-abs(abs(x)-32.))/7.)*smooth((14.-abs(y-34.))/5.)
    return np.clip(face,0.,1.)


def assess(view,folder):
    from .generate_textures import load_level,png
    from .reconstruct_face import restore
    from .raster import sample
    from .regions import blur
    from .bake import check_normals
    opt=CONFIG['normals']
    v,_,q,_=load_level(0,1)
    v=v.astype('float64')+np.load(folder/'delta.npy')
    cam=restore(CP/'03_relief')[0].cameras[0]
    n=recompute(v,q)
    base=n@cam.r.T
    conf=domain(view,v,q,n,cam)
    rect=read(WORK/'inputs.json')['rect']
    projected=cam.project(v)-rect[:2]
    samples=[]
    for tag in ['observed','rendered']:
        stack=[]
        for i in range(len(opt['resolutions'])):
            normals=np.load(WORK/(tag+'_'+str(i)+'.npy'))[0].astype('f')
            if not i:
                png(WORK/(tag+'_normal.png'),.5+.5*normals)
            # A broad spatial band avoids treating image compression as shape.
            stack.append(sample(blur(normals,3.05*view['row']['face_width_px']/710.),projected))
        samples.append(np.stack(stack,axis=0))
    photo,rendered=samples
    calibration,axes=calibrate_axes(base,np.median(rendered,axis=0),conf)
    original=unit(np.median(photo,axis=0)*axes['signs'])
    mismatch=angles(original,calibration)
    spread=np.mean(np.linalg.norm(np.std(photo-rendered,axis=0),axis=1)[conf>.45])
    uncertainty=np.linalg.norm(np.std(photo-rendered,axis=0),axis=1)
    support=conf/(1.+(uncertainty/.162)**2)/(1.+(mismatch/opt['max_diff_deg'])**4)
    support/=1.+(angles(base,calibration)/35.)**4
    support[~np.isfinite(support)]=0.
    # The paired estimator cancels model bias. The direct term is weak
    # because normal directions come from a generic scene model.
    signal=(original-calibration)*opt['differential_gain']+(original-base)*opt['direct_gain']
    goal=unit(base+signal*support[:,None])@cam.r
    verdict=(min(axes['correlations'][:2])>opt['minimum_correlation'] and
             axes['correlations'][2]>.16 and np.count_nonzero(support>.19)>150)
    if verdict:
        revised=integrate(v,q,cam,goal,support,opt['max_mm'])
    else:
        revised=v.copy()
    candidate=recompute(revised,q)
    active=support>.15
    if not active.any():
        raise ValueError('No reliable surface normals')
    def gap(a,b):
        return np.average(angles(a,b)[active],weights=support[active])
    delta=revised-v
    stats=dict(parent=folder.name,axes=axes,compatible=bool(verdict),
          rendered_vs_geometry_deg=gap(n,calibration@cam.r),
          photo_vs_render_deg=gap(original,calibration),differential_std=spread,
          angle_prior_before_deg=gap(n,goal),angle_prior_after_deg=gap(candidate,goal),
          photo_before_deg=gap(n,original@cam.r),photo_after_deg=gap(candidate,original@cam.r),
          supported_vertices=int(active.sum()),max_displacement_mm=np.linalg.norm(delta,axis=1).max(),
          rms_displacement_mm=np.sqrt(np.mean((delta[active]**2).sum(1))),
          max_projection_change_px=abs(cam.project(revised)-cam.project(v)).max(),
          triangle_reversals=check_normals(v,revised,q),limits='Screen-space monocular normal prior, unknown absolute depth.',
          version=read(WORK/'inputs.json'))
    stats['compatible']=bool(verdict and stats['triangle_reversals']==0 and
            stats['angle_prior_after_deg']<stats['angle_prior_before_deg'] and
            stats['photo_after_deg']<stats['photo_before_deg'])
    write(WORK/'validation.json',stats)
    np.savez(WORK/'integrated.npz',adjustment=delta,weight=support,camera_normals=original,target=goal)
    return stats


def main(folder=None):
    from .intrinsic_light import compute
    from .analyze_photos import selected
    from .feedback import WORK as FEEDBACK
    WORK.mkdir(exist_ok=True)
    folder=folder or FEEDBACK/'p11_lateral'
    try:
        if not CONFIG['normals'].get('enabled'):
            raise ValueError('Normal prior disabled')
        view=selected()[0]
        compute(view,folder,WORK,'normal')
        stats=assess(view,folder)
    except (OSError,RuntimeError,ValueError,ImportError) as exc:
        stats=dict(parent=folder.name,compatible=False,reason=str(exc),fallback='Preserve prior verified geometry')
        write(WORK/'validation.json',stats)
    print(stats,flush=True)
    return stats


if __name__=='__main__':
    main()
