"""Match the thin frontal transition into the close crop without losing hidden scalp roots."""
import cv2 as cv
import numpy as np
from .common import ROOT,CP,read
from .feedback import load_rgb
from .groom import unit,strands,scatter
from .groom_evidence import ridge,steer
from .hair_density import geometry
from .regions import masks,smooth,blur
from .raster import sample
from .lash_fit import revise


def signed(region,line):
    """Positive inside the hairline, absent a traced boundary use the segmentation."""
    img=np.zeros(region.shape,dtype='uint8')
    if line is not None and len(line)>2:
        points=np.array(line,dtype=np.int32)
        tail=np.array([[points[-1,0],0],[points[0,0],0]])
        cv.fillPoly(img,[np.vstack([points,tail]).astype(np.int32)],1)
    else:
        img[:]=region>.55
    return cv.distanceTransform(img,cv.DIST_L2,5)-cv.distanceTransform(1-img,cv.DIST_L2,5)


def transition(d,residual,observed):
    border=smooth((d+12.)/22.)*smooth((34.-d)/19.)
    return np.clip(border*observed*(.125+.875*smooth((residual+.048)/.169)),0.,1.)


def guard(direction,normals,minimum):
    unit_d=unit(direction)
    dot=np.sum(unit_d*normals,1,keepdims=True)
    tangent=unit(unit_d-dot*normals)
    forward=minimum*normals+np.sqrt(1.-minimum**2)*tangent
    return np.where(dot>minimum,unit_d,unit(forward))


def guide(lines,cam,normals,xy,field,coherence,amount):
    target=sample(field,xy)
    a=.5*np.arctan2(target[:,1],target[:,0])
    b=cam.project(lines[:,-1])-xy
    turn=(a-np.arctan2(b[:,1],b[:,0])+np.pi/2.)%np.pi-np.pi/2.
    alpha=smooth((sample(coherence,xy)-.063)/.51)
    # Screen-space y points down. Rodrigues' axis points away from the camera.
    ang=amount*np.clip(turn,-.93,.93)*alpha
    guided=steer(lines,cam,ang)
    offset=guided[:,-1]-guided[:,0]
    corrected=guard(offset,normals,.32)*np.linalg.norm(offset,axis=1,keepdims=True)
    t=np.linspace(0.,1.,lines.shape[1])[None,:,None]
    guided+=t*(corrected-offset)[:,None]
    return guided.astype('f'),ang


def candidates(parent,cam,depth,field,coherence,margin,excess,ridge_prob,opt,rng):
    from .face_model import triangulate
    from .generate_textures import load_level
    from .bake import recompute
    v,_,q,_=load_level(0,1)
    v+=np.load(parent/'delta.npy')
    n=recompute(v,q)
    tri=triangulate(q[:11144*4])
    mid=v[tri].mean(1)
    front=(mid[:,1]>24.)&(mid[:,2]>5.)
    tri=tri[front]
    mid=mid[front]
    edge=sample(margin,cam.project(mid))
    loc=tri[(edge>-25.)&(edge<46.)]
    if not len(loc):
        return np.empty((0,5,3),'f'),np.empty((0,5),'f'),{}
    a,b,c=v[loc].transpose(1,0,2)
    area=.5*np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()
    roots,normals=scatter(v,n,loc,max(100,round(area*opt['density_per_mm2']*1.83)),rng)
    xy=cam.project(roots)
    d=sample(margin,xy)
    seen=smooth((3.3-abs(cam.depth(roots)-sample(depth,xy)))/2.9)
    prob=transition(d,sample(excess,xy),seen)
    prob*=.56+.44*smooth(sample(ridge_prob,xy)/.054)
    picked=np.flatnonzero(rng.random(len(d))<prob)
    if len(picked)>opt['front_count']:
        picked=rng.choice(picked,opt['front_count'],replace=False)
    if len(picked)==0:
        return np.empty((0,5,3),'f'),np.empty((0,5),'f'),{}
    p=roots[picked]
    n=normals[picked]
    x,y,z=p.T
    strength=smooth((d[picked]+8.)/26.)
    temporal=smooth((abs(x)-44.)/28.)
    bend=np.c_[x*.006+opt['shear_x'],1.-.97*temporal,-.87-.11*temporal]
    tangent=unit(bend-n*(bend*n).sum(1,keepdims=True))
    axis=unit(n*.84+tangent*1.09)
    length=opt['buzz_mm']*rng.uniform(.67,1.12,len(x))*(.64+.36*strength)
    radius=opt['radius_mm']*(.72+.28*strength)
    new,rad=strands(p,n,axis,length,radius,rng,bend=tangent*.16,scatter_angle=.183,tip=.57,depth=.089)
    new,angle=guide(new,cam,n,xy[picked],field,coherence,opt['axis_gain'])
    return new,rad,dict(count=len(picked),mean_radius_mm=np.mean(rad[:,0]),
        margin_p05_median_p95=np.percentile(d[picked],[5,50,95]),p90_rotation_deg=np.degrees(np.percentile(abs(angle),90)))


def inputs(view,image):
    px=view['row']['face_width_px']/710.
    d=signed(masks(view)['scalp'],view['ann'].get('hairline'))/px
    ref=cv.cvtColor(view['rgb'].astype('f')/255.,cv.COLOR_RGB2GRAY)
    rend=cv.cvtColor(image,cv.COLOR_RGB2GRAY)
    front=blur(rend-ref,5.3*px)
    return px,d,ref,rend,front


def proposal(parent,folder,cfg,view):
    """Match the frontal hairline density falloff to local photo contrast and steer the transition by the measured hair field."""
    opt=read(ROOT/'configs/crop.json')
    image=load_rgb(parent/'matched.png',view['rgb'].shape[1::-1])
    px,d,ref,rend,excess=inputs(view,image)
    evidence,field,confidence=ridge(ref,(d>-19.),px)
    cam,depth,nrm=geometry(parent)
    rng=np.random.default_rng(opt['seed'])
    def adjust(key,p,r):
        if key!='scalp':
            return p,r,{}
        q,w,stats=candidates(parent,cam,depth,field,confidence,d,excess,evidence,opt,rng)
        xy=cam.project(p[:,0])
        delta=sample(d,xy)
        seen=smooth((4.7-abs(cam.depth(p[:,0])-sample(depth,xy)))/4.25)
        seen*=smooth((p[:,0,2]-24.)/23.)*smooth((p[:,0,1]-58.)/29.)
        seen*=smooth((96.-delta)/28.)
        ids=np.flatnonzero(seen>.001)
        if len(ids):
            normal=unit(sample(nrm,xy[ids]))
            p[ids],angle=guide(p[ids],cam,normal,xy[ids],field,confidence,seen[ids]*opt['axis_gain'])
            stats.update(old_guides_steered=len(ids),p90_old_turn_deg=np.degrees(np.percentile(abs(angle),90)))
        response=np.clip(-sample(excess,xy)/.123,-.29,1.)
        r*=1.-opt['frontal_taper']*(seen*response)[:,None]
        stats['retained']=len(p)
        stats['inserted']=len(q)
        return np.concatenate([p,q]),np.concatenate([r,w]),stats
    info=revise(parent,folder,cfg,adjust)
    cfg['groom']['specular']['scalp']=opt['specular']
    cfg['groom']['scalp_brightness']=opt['brightness']
    cfg['quality']=opt['samples']
    return dict(**info,settings=opt)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    def score(place):
        px,d,ref,rend,excess=inputs(view,load_rgb(place/'matched.png',view['rgb'].shape[1::-1]))
        y,x=np.ogrid[:len(d),:d.shape[1]]
        y0=np.percentile(view['pts'][:,1],5)
        near=(abs(d)<30)&(y<y0)&np.isin(view['seg'],[1,3])
        if not np.any(near):
            return dict(value=1.)
        diff=abs((rend-blur(rend,2.2*px))-(ref-blur(ref,2.2*px)))
        high=float(diff[near].mean())
        low=float(abs(excess[near]).mean())
        return dict(value=low+.42*high,coarse=low,detail=high,area=int(near.sum()))
    a,b=score(parent),score(folder)
    return b['value']<a['value'],dict(before=a,after=b)
