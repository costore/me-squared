"""Photo guided bending of short 3D hairs around their registered surface normals."""
import numpy as np
import cv2 as cv
from .common import CP,ROOT,read,write,digest
from .regions import blur,smooth
from .raster import sample

OPT=read(ROOT/'configs/goatee.json')


def lowpass(x,weight,radius):
    return blur(x*weight,radius)/np.maximum(1.e-6,blur(weight,radius))


def ridges(image,fit,px):
    """Bandpass signal from eligible samples only, retaining dark and pale strokes."""
    if image.shape!=fit.shape or not np.any(fit) or px<=0:
        raise ValueError('Missing registered hair details')
    w=fit.astype('f')
    x=image.astype('f')
    band=lowpass(x,w,1.88*px)-lowpass(x,w,.466*px)
    return np.clip(band,-.10,.10)*w


def steer(p,n,theta,scale):
    """Vary tangent azimuth and span. The normal component is conserved exactly."""
    if (p.ndim!=3 or n.shape!=(len(p),3) or not np.allclose(np.linalg.norm(n,axis=1),1.,atol=1.e-4)
         or np.shape(theta)!=np.shape(scale) or len(theta)!=len(p)):
        raise ValueError('Curve basis must have one surface normal per root')
    shape=(len(p),1,1)
    base=p[:,:1]
    offset=p-base
    u=n[:,None,:]
    lift=(u*offset).sum(-1,keepdims=True)*u
    tangent=offset-lift
    rot=theta.reshape(shape)
    fixed=base+lift+scale.reshape(shape)*(tangent*np.cos(rot)+np.cross(u,tangent)*np.sin(rot))
    fixed[:,0]=p[:,0]
    return fixed


def strength(xy,signal,allowed,px,sign):
    """Follow the ridge along the strand and look for contrast across its width."""
    v=np.gradient(xy,axis=1)
    n=np.stack([-v[:,:,1],v[:,:,0]],axis=-1)
    n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),.001)
    center=sample(signal,xy)
    w=sample(allowed.astype('f'),xy)
    variation=[]
    for q in (-1.35,1.35):
        side=xy+q*px*n
        valid=sample(allowed.astype('f'),side)
        variation.append((center-sample(signal,side))*valid)
    response=sign[:,None]*(.53*center+.235*(variation[0]+variation[1]))
    length=np.linalg.norm(v,axis=-1)
    mass=np.minimum(length,3.*px)*np.linspace(.2,1.,len(xy[0]))
    overlap=(w*mass).sum(1)/np.maximum(.001,mass.sum(1))
    merit=(w*mass*(np.clip(response,-.055,.066)+.006*np.tanh(response/.009))).sum(1)
    merit/=np.maximum(.64*mass.sum(1),np.maximum(.001,(w*mass).sum(1)))
    return merit,overlap


def directions(a,b,w,px):
    """Compare structure tensors in axial orientation space on disjoint support."""
    if w.sum()<16:
        raise ValueError('Insufficient patch area')
    full=(w>0).astype('u1')
    valid=cv.erode(full,np.ones((3,3),'u1'))*w
    def energy(x):
        g=lowpass(x.astype('f'),w.astype('f'),.62*px)
        dx=cv.Sobel(g,cv.CV_32F,1,0,scale=.125)
        dy=cv.Sobel(g,cv.CV_32F,0,1,scale=.125)
        def sm(signal):
            return lowpass(signal,valid.astype('f'),3.1*px)
        return np.stack([sm(dx*dx-dy*dy),sm(2.*dx*dy),.36*sm(dx*dx+dy*dy)],-1)
    if valid.sum()<8:
        raise ValueError('No common visible patch')
    return float(np.average(np.linalg.norm(energy(a)-energy(b),axis=-1),weights=valid))


def fair(p):
    """Diffuse curvature along each shaft without changing its contact or tip."""
    q=p.copy()
    for _ in range(6):
        q[:,1:-1]+=.31*(q[:,2:]+q[:,:-2]-2.*q[:,1:-1])
    return q


def search(p,n,project,image,fit,pigment,px,opt=OPT):
    if len(p)==0 or len(pigment)!=len(p):
        raise ValueError('No registered hair population')
    signal=ridges(image,fit,px)
    def measure(q):
        xy=project(q)
        value,coverage=strength(xy,signal,fit,px,np.ones(len(xy)))
        # Hair close to the white end of the calibrated reflectance ramp
        # needs a light stroke. A dark hair requires a strong, sustained
        # glint before assigning a light return to it.
        bias=.019*(1.-np.clip(pigment/.53,0.,1.))
        merit=np.maximum(value-.028*smooth((pigment-.28)/.45),-value-bias)
        return merit*smooth((coverage-.24)/.58),coverage,value
    p0=fair(p)
    best,w,y=measure(p0)
    raw=best.copy()
    angle=np.zeros(len(p))
    span=np.ones(len(p))
    for a in opt['roll']:
        for scale in opt['projected_length']:
            if a==0. and scale==1.:
                continue
            target=steer(p0,n,np.full(len(n),a),np.full(len(n),scale))
            shift=np.linalg.norm(target-p,axis=-1).max(1)
            score,weight,value=measure(target)
            penalty=.0041*shift**2+.016*a*a+.028*(scale-1.)**2+.00047
            hit=(score-penalty>best)&(score>.0029)&(shift<=opt['max_mm'])&(weight>.35)
            best[hit]=(score-penalty)[hit]
            angle[hit]=a
            span[hit]=scale
            w[hit]=weight[hit]
            y[hit]=value[hit]
    return dict(azimuth=angle,scale=span,response=y,support=w,merit=best,gain=best-raw)


def doubled(p):
    out=np.empty((len(p),2*p.shape[1]-1,3),p.dtype)
    out[:,::2]=p
    out[:,1::2]=.5*(p[:,:-1]+p[:,1:])
    return out


def guard(p,t,surface,opt=OPT,origin=None):
    from .beard_cut import clearance
    if (p.shape!=t.shape or not np.array_equal(p[:,0],t[:,0]) or not np.isfinite(t).all()):
        raise ValueError('Tangent update moved a follicle or invalidated a shaft')
    q,proof=clearance(t,surface,np.ones(len(t),bool),opt['position_floor_mm'])
    a=surface.distance(doubled(p))[0] if origin is None else origin
    b=surface.distance(doubled(q))[0]
    crossings=((b<-.006)&(a>=.0))|((b<-.022)&(b<a-.016))
    shift=np.linalg.norm(q-p,axis=-1).max(1)
    revert=(shift>opt['max_mm'])|crossings.any(1)
    q[revert]=p[revert]
    proof.update(reverted=int(revert.sum()),crossing=int(crossings.any(1).sum()),
                 bounded=int((shift>opt['max_mm']).sum()),moved=int(((shift>.001)&~revert).sum()),
                 paired_minimum_mm=float(np.where(revert,a[:,-1],b[:,-1]).min()))
    return q,proof


def measure(ctx,render,opt=OPT):
    from .beard_cut import discrepancy
    out={}
    for name,field in [('fit',~ctx['held']),('held',ctx['held'])]:
        rows={}
        for zone in opt['zones']:
            w=ctx['parts'][zone]*field
            a=ctx['photo']
            row=discrepancy(a,render,w,ctx['px'])
            energy=directions(a,render,w,ctx['px'])
            rows[zone]=dict(row,direction=energy,loss=row['loss']+opt['direction_factor']*energy)
        totals={k:float(np.mean([v[k] for v in rows.values()])) for k in next(iter(rows.values()))}
        out[name]=dict(totals,**rows)
    return out


def winner(rows):
    return min(range(len(rows)),key=lambda i:rows[i]['fit']['loss'])


def admit(ref,test,opt=OPT):
    gate=opt['gate']
    for split in ('fit','held'):
        b,a=ref[split],test[split]
        if not (a['loss']<gate[split]*b['loss'] and
                all(a[k]['loss']<=gate[k]*b[k]['loss']+1.e-6 for k in opt['zones']) and
                all(a[k]<=gate[k]*b[k]+1.e-7 for k in gate if k not in (*opt['zones'],'fit','held'))):
            return False
    return True


def apply(ctx,ids,n,info,w,mode,opt=OPT):
    """Only the two registered masks contribute. Preserve individual calibre and colour variation."""
    if len(mode)!=5 or not all(0.<=v<=1. for v in mode) or not np.all((0.<=w)&(w<=1.)):
        raise ValueError('Unbounded hair transform')
    p,r,c=[ctx[k].copy() for k in ('p','r','c')]
    if not any(mode):
        return p,r,c
    smoothing,turn,length,gauge,reflect=mode
    v=p[ids]
    v=v+smoothing*w[:,None,None]*(fair(v)-v)
    angle=w*turn*info['azimuth']
    span=1.+length*w*(info['scale']-1.)
    p[ids]=steer(v,n,angle,span)
    gain=opt['response']
    valid=smooth((info['support']-.31)/.48)
    merit=smooth((info['merit']-.007)/.037)
    glint=valid*smooth((-info['response']-.025)/.036)
    # Reintroduce a light stroke only if the photo actually has one.
    bright=gain['light']*glint+gain['weak']*(1.-merit)*valid
    c[ids]+=w*reflect*(1.-c[ids])*np.minimum(.93,bright)
    taper=np.linspace(.19,1.,r.shape[1])
    lift=gain['max_thickness']*merit
    cut=gain['max_taper']*(1.-merit)
    r[ids]=np.minimum(.094,r[ids]*(1.+(gauge*valid*w)[:,None]*(lift[:,None]-cut[:,None]*taper)))
    return p,r,c


def candidates(ctx,lab,opt=OPT):
    from .facial_fibres import store
    region=sum(ctx['parts'][k] for k in opt['zones'])
    coverage=sample(region,ctx['xy']).mean(1)
    keep=coverage>opt['support']
    w=smooth((coverage[keep]-opt['support'])/.72)
    ids=ctx['ids'][keep]
    p=ctx['p'][ids]
    surface=ctx['surface']
    origin,n=surface.distance(doubled(p))
    def project(x):
        return ctx['cam'].project(x)-.5-np.asarray(ctx['rect'][:2])
    normal=n[:,0]
    info=search(p,normal,project,ctx['photo'],~ctx['held'],ctx['c'][ids],ctx['px'],opt)
    rows=[]
    for i,mode in enumerate(opt['variants']):
        q,r,c=apply(ctx,ids,normal,info,w,mode,opt)
        if any(mode[:3]):
            q[ids],safety=guard(p,q[ids],surface,opt,origin)
        else:
            safety=dict(moved=0,reverted=0)
        moved=np.linalg.norm(q[ids]-p,axis=-1).max(1)
        turn=np.diff(q[ids],n=2,axis=1)
        data=dict(controls=mode,contact=safety,n=len(ids),max_mm=float(moved.max()),
            mean_mm=float(moved.mean()),curvature=float(np.linalg.norm(turn,axis=-1).mean()),
            recalibrated=int((abs(c-ctx['c'])>.001).sum()),glints=int((c[ids]>.36).sum()))
        rows.append(store(lab,i,'beard',q,r,c,ctx['p'][:,0],data))
    return rows


def box(ctx,opt=OPT):
    w=sum(ctx['parts'][k] for k in opt['zones'])
    y,x=np.where(w>0.)
    if not len(x):
        raise ValueError('Missing beard observations')
    a,b,x1,y1=ctx['rect']
    d=int(np.ceil(28*ctx['px']))
    return list(map(int,[max(a,a+x.min()-d),max(b,b+y.min()-d),
                         min(x1,a+x.max()+d+1),min(y1,b+y.max()+d+1)]))


def compare(src,ctx,view,lab,rows,name,opt=OPT):
    from . import facial_fibres as f
    series=f.expose(src,lab/name,view,dict(ctx,rect=box(ctx,opt)),rows,opt[name+'_seed'],opt[name+'_samples'])
    scores=[measure(ctx,img,opt) for img in f.plates(series,len(rows),ctx)]
    plan=read(series/'plan.json')
    result=dict(trials=rows,scores=scores,series=series.relative_to(lab).as_posix(),
                seed=plan['seed'],samples=plan['samples'],sha=digest(series/'series.json'))
    write(lab/(name+'.json'),result)
    return result


def study(src,lab,view,opt=OPT):
    from . import facial_fibres as f
    ctx=f.geometry(src,view,'beard')
    rows=candidates(ctx,lab/'controls',opt)
    preview=compare(src,ctx,view,lab,rows,'preview',opt)
    index=winner(preview['scores'])
    held=admit(preview['scores'][0],preview['scores'][index],opt)
    result=dict(model=digest(src/'portrait.blend'),version=src.name,settings=opt,
                chosen=index,trial=rows[index],preview=digest(lab/'preview.json'),
                passed_preview=held,passed=False)
    if index:
        repeat=compare(src,ctx,view,lab,[rows[0],rows[index]],'confirm',opt)
        result.update(confirm=digest(lab/'confirm.json'),
                      passed=held and admit(*repeat['scores'],opt))
    write(lab/'review.json',result)
    return result
