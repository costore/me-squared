"""Place an eye light by backtracking observed corneal and spectacle directions in the studio."""
import numpy as np
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/studio-reflex.json')


def window(grid,include_lens,opt=OPT):
    """Equally spaced samples of the entire spectacle zone and the exposed cornea."""
    if grid<3:
        raise ValueError('The return grid is too coarse')
    extent=opt['lens_field'] if include_lens else [1.77,1.12]
    unit=2.24/(grid-1)
    return tuple(np.linspace(-n,n,1+2*round(n/unit)) for n in extent)


def plane(points,rays,y):
    p,d=map(lambda m:np.asarray(m,dtype='d'),(points,rays))
    if (p.ndim!=2 or p.shape!=d.shape or p.shape[1]!=3 or
            not np.isfinite(p).all() or not np.isfinite(d).all() or not np.isfinite(y)):
        raise ValueError('Plane intersection needs finite points and directions')
    t=np.divide(y-p[:,1],d[:,1],out=np.full(len(p),np.nan),where=abs(d[:,1])>1.e-8)
    t[t<=0.]=np.nan
    return (p+t[:,None]*d)[:,[0,2]]


def observed(paths,opt):
    pitch=opt['spacing_m']
    bounds=np.asarray(opt['bounds'])
    axes=[np.arange(lo,hi+.5*pitch,pitch) for lo,hi in bounds]
    shape=tuple(len(a) for a in axes[::-1])
    xy=plane(paths[:,5:8],paths[:,8:11],opt['depth_m'])
    idx=(xy-bounds[:,0])/pitch
    valid=(idx>=0.).all(1)&(idx<np.array(shape[::-1])-.51).all(1)
    u,v=paths[:,3],paths[:,4]
    cornea=paths[:,2]==2
    # Give the upper third and the two off-axis regions of the visible cornea
    # more weight. A reflected panel across a spectacle lens is a different path.
    for j,view in enumerate(opt['views']):
        for k in range(2):
            local=(paths[:,0]==j)&(paths[:,1]==k)
            pupil=local&cornea&(u*u+v*v<.91**2)
            total=pupil.sum()
            if total<47:
                continue
            top,bottom=np.percentile(v[pupil],[6.,94.])
            visible=(v-top)/max(.21,bottom-top)
            confidence=np.exp(-.5*(((abs(u)-.305)/.279)**2+((visible-.342)/.334)**2))
            field=np.zeros((*shape,3),'f')
            weight=opt['weights'][j]
            take=local&valid
            a,b=np.rint(idx[take]).astype('i').T
            coverage=pupil[take].astype('f')
            glare=(~cornea[take])*(.45+.55*(np.abs(u[take])<.96))
            values=np.column_stack([coverage,confidence[take]*coverage,glare])
            np.add.at(field,(b,a),values/total)
            yield axes,dict(view=view,eye=k,n=int(total),weight=weight),field


def blocked(label,total,flare,opt):
    """A clear eye on one side cannot compensate for a blocked opposite one."""
    if label['view'] in ('front','matched'):
        return (total<opt['minimum_return'])|(flare>opt['outer_flare'])
    return np.zeros_like(total,dtype=bool)


def candidates(paths,opt=OPT):
    import cv2 as cv
    if len(paths)==0 or paths.ndim!=2 or paths.shape[1]!=11 or opt['spacing_m']<=0.:
        raise ValueError('Missing camera returns')
    measurements=list(observed(paths,opt))
    if not measurements:
        raise ValueError('No unobstructed iris found')
    fields=[]
    x,z=measurements[0][0]
    pitch=opt['spacing_m']
    minimum,maximum=opt['area']
    for panel in opt['panels_mm']:
        w,h=np.maximum(np.rint(np.asarray(panel)*.001/pitch/2).astype(int)*2+1,1)
        score=np.zeros((len(z),len(x)))
        data=[]
        for _,label,field in measurements:
            obs=cv.boxFilter(field,-1,(int(w),int(h)),normalize=False,borderType=cv.BORDER_CONSTANT)
            total,glint,flare=np.moveaxis(np.maximum(0.,obs),2,0)
            goodness=np.minimum(1.,glint/minimum)+.29*np.minimum(1.,glint/maximum)
            goodness-=.81*np.maximum(0.,total-maximum)/maximum
            goodness-=1.25*np.minimum(6.,flare/opt['max_glare'])
            score+=label['weight']*goodness
            score[blocked(label,total,flare,opt)]=-np.inf
            data.append((label,obs))
        # Reject apertures outside the region over which glare could be tested.
        score[:h//2]=-np.inf
        score[-(h//2+1):]=-np.inf
        score[:,:w//2]=-np.inf
        score[:,-(w//2+1):]=-np.inf
        fields.append((score,data,panel))
    proposals=[]
    for _ in range(opt['max_panels']):
        scores=[r[0].max() for r in fields]
        idx=np.argmax(scores)
        score,data,panel=fields[idx]
        j,i=np.unravel_index(np.argmax(score),score.shape)
        if score[j,i]<=.0:
            break
        summary=[dict(label,area=field[j,i,0],target=field[j,i,1],glare=field[j,i,2])
                 for label,field in data]
        proposals.append(dict(location=[x[i],opt['depth_m'],z[j]],size=(np.array(panel)*.001).tolist(),
            score=float(score[j,i]),paths=summary))
        near=(x[None,:]-x[i])**2+(z[:,None]-z[j])**2<opt['min_separation_m']**2
        for field,_,_ in fields:
            field[near]=-np.inf
    return proposals


def visibility_cost(measure):
    # All magnitudes are normalized display values. Studio portraits may carry a
    # brighter corneal return than the reference room, with the pupil preserved.
    m=measure
    median=max(.0,.061-m['median'])+max(.0,m['median']-.155)
    darkness=max(.0,m['near_black']-.105)
    wash=max(.0,m['active']-.116)+max(.0,m['cluster']-.052)
    low=max(.0,.019-m['active'])
    peak=max(.0,.387-m['peak'])+max(.0,m['peak']-.948)
    return .235*median+.095*darkness+.41*wash+.526*low+.064*peak


def trace(source,base,profiles,opt=OPT):
    from .runtime import blender
    base.mkdir(parents=True,exist_ok=True)
    profile=next(item for item in profiles if item['name']==opt['anchor'])
    spec=base/'paths.json'
    cfg=dict(scene=digest(source),profile=profile,options=opt)
    if spec.is_file() and read(spec)!=cfg:
        raise ValueError('Studio aperture calibration needs a fresh source')
    write(spec,cfg)
    meta=base/'directions.json'
    if not meta.is_file():
        blender('studio glints','studio_paths',base,file=source,log=base/'trace.log')
    check=read(meta)
    returns=base/'paths.npy'
    if check['params']!=digest(spec) or check['hash']!=digest(returns):
        raise ValueError('Incomplete aperture study')
    result=candidates(np.load(returns),opt)
    write(base/'positions.json',dict(source=check['hash'],candidates=result))
    return result


def trials(profiles,panels,opt=OPT):
    import copy
    anchor=next(p for p in profiles if p['name']==opt['anchor'])
    batch=[]
    for i,style in enumerate(opt['styles']):
        if style['index']>=len(panels):
            continue
        geometry=panels[style['index']]
        record=copy.deepcopy(anchor)
        record['name']='iris_panel_%02d'%(i+1)
        record['eyelight']=dict(location=geometry['location'],size=geometry['size'],
               color=opt['color'],power=opt['power'][style['brightness']])
        record['lights']['Softbox'][2]*=style['key']
        record['lights']['Bounce'][2]*=style['fill']
        record['environment']*=style['bounce']
        record['exposure']+=style['exposure']
        batch.append(record)
    return batch
