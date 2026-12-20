"""Fit reflectance inside the alar rim and vestibule, keeping the observed asymmetric profile."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from .regions import smooth

OPT=read(ROOT/'configs/nose-tissue.json')


def fields(points,opt=OPT):
    x,y,z=points.T
    a,b,c=opt['centres']
    rx,ry,rz=opt['radii']
    low,inferior,superior,tip=opt['depth']
    u=(abs(x)-a)/rx
    v=(y-b-opt['slope']*(z-c))/ry
    t=(z-c)/rz
    dist=u*u+v*v+.5*t*t
    gate=smooth((z-low)/(inferior-low))*smooth((tip-z)/(tip-superior))
    gate*=smooth((abs(x)-2.2)/2.87)
    core=gate*smooth((1.18-dist)/.83)
    rim=gate*smooth((2.22-dist)/1.5)*(1.-core)
    return np.stack([core,rim],-1)


def update(points,data,coefs,opt=OPT):
    c=np.asarray(coefs)
    if c.shape!=(2,5) or not np.isfinite(c).all() or (c<0.).any() or (c>np.asarray(opt['maximum'])+1.e-7).any():
        raise ValueError('Out of range vestibule controls')
    interior,alare=fields(points,opt).T
    p,q,u,v,film=c[(points[:,0]>0).astype(int)].T
    red=(p*interior+u*alare)[:,None]*np.asarray(opt['red'])
    diffuse=(q*interior+v*alare)[:,None]*np.asarray(opt['diffuse'])
    change=np.clip(red+diffuse,-np.array(opt['max_rgb']),opt['max_rgb'])
    out=dict(albedo=np.clip(data['albedo']+change,0.,1.))
    for k,scale in opt['wet'].items():
        if k in data:
            out[k]=np.clip(data[k]+scale*film*(interior+.42*alare),0.,1.)
    return out


def estimate(goal,ref,probes,w,opt=OPT):
    """Recover a bounded five-parameter tissue response per side from actual scene changes."""
    from scipy.optimize import minimize
    if (len(probes)!=5 or goal.shape!=ref.shape or probes.shape[1:]!=goal.shape
          or w.shape!=goal.shape[:2] or w.sum()<100 or w.min()<0):
        raise ValueError('Incomplete vestibule response')
    active=w>1.e-6
    A=probes[:,active].reshape(5,-1).T
    d=(goal-ref)[active].ravel()
    m=(w[active,None]*np.array([.44,.35,.21])).ravel()
    m/=m.sum()
    if not np.isfinite(A).all() or abs(A).max()<.007:
        raise ValueError('No measurable warm tissue response')
    x=np.zeros(5)
    for _ in range(opt['iterations']):
        influence=m/np.hypot(1.,(A@x-d)/opt['epsilon'])
        grad=A.T*influence
        normal=grad@A+opt['regularizer']*np.eye(5)
        z=grad@d
        def fun(x):
            t=normal@x
            return 5.e5*np.dot(x,t-2.*z),1.e6*(t-z)
        result=minimize(fun,x,method='L-BFGS-B',jac=True,bounds=[(0.,cap) for cap in opt['maximum']],
               options=dict(maxiter=128,ftol=1.e-12))
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError('Unresolved alar spectrum')
        x=result.x
    return x,dict(control=float(m@abs(d)),predicted=float(m@abs(d-A@x)),seen=len(d)//3)


def better(a,b,opt=OPT):
    gate=opt['gate']
    for key in ['fit','held']:
        for before,after in zip(a[key],b[key],strict=True):
            if (not after['loss']<before['loss']*gate[key] or
                  any(after[k]>v*before[k]+1.e-6 for k,v in gate.items() if k not in ('fit','held'))):
                return False
    return True


def footprint(view):
    import cv2 as cv
    marks=np.asarray(view['ann']['nostrils'])
    px=view['row']['face_width_px']/710.
    extent=marks.reshape(-1,2)
    if marks.shape[0]!=2 or not marks[0,:,0].mean()<marks[1,:,0].mean():
        raise ValueError('Two separate openings required')
    a,b=np.maximum(0,np.floor(extent.min(0)-57*px).astype(int))
    c,d=np.minimum(view['rgb'].shape[1::-1],np.ceil(extent.max(0)+57*px).astype(int))
    y,x=np.mgrid[b:d,a:c]
    masks=[]
    for pts in marks:
        core=cv.fillPoly(np.zeros(x.shape,'u1'),[np.rint(pts-[a,b]).astype('i')],1)
        radius=cv.distanceTransform(1-core,cv.DIST_L2,5)/px
        rim=smooth((9.5-radius)/4.)*(1.-core)
        outer=smooth((27.-radius)/9.)*(1.-core-rim)
        masks.append(dict(delta=core.astype('f'),rim=rim,wide=outer))
    cell=max(3,round(4.3*px))
    held=((x//cell+2*(y//cell))%5)==3
    return [int(i) for i in (a,b,c,d)],masks,held,px


def sites(src,opt=OPT):
    from .surface_atlas import chart,spread
    high=CP/read(src/'params.json')['material']['bake_dir']
    valid=np.load(CP/'05_skin/valid.npy')
    with np.load(high/'registered.npz') as data:
        v=np.load(high/'portrait_sculpt.npy')
        region=fields(v,opt).max(1)
        y,x,p=chart(v,data['q'],data['uv'],region,len(valid))
    keep=fields(p,opt).max(1)>1.e-5
    y,x,p=y[keep],x[keep],p[keep]
    if len(p)<1000 or len(p)>.018*valid.size:
        raise ValueError('Unexpected extent of the nasal field')
    changed=np.zeros_like(valid)
    changed[y,x]=True
    dst,source=spread(valid|changed,changed,24)
    return y,x,p,dst,source


def treatments(src,lab,support,controls,opt=OPT):
    from .pigment_delta import export
    from .palpebral import map_data
    y,x,p,dst,source=support
    rows=[dict(folder=src.relative_to(CP).as_posix(),channels={})]
    if np.any(controls[0]):
        raise ValueError('Unmodified baseline required')
    folders=[lab/f'{i:02d}' for i in range(1,len(controls))]
    rows.extend(dict(folder=f.relative_to(CP).as_posix(),channels={}) for f in folders)
    maps=['albedo',*opt['wet']]
    values={}
    for key in maps:
        img=map_data(src/(key+'.png'))
        values[key]=img[y,x].copy()
    changes=[update(p,values,q,opt) for q in controls[1:]]
    for key in maps:
        img=map_data(src/(key+'.png'))
        raw=img.reshape(-1,*img.shape[2:])
        for v,f,row in zip(changes,folders,rows[1:],strict=True):
            img[y,x]=v[key]
            raw[dst]=raw[source]
            row['channels'][key]=export(src,f,key,img)
    return rows


def exposures(src,lab,view,support,controls,stage,opt=OPT):
    from .pigment_delta import capture
    from .feedback import load_rgb
    size=list(view['rgb'].shape[1::-1])
    setting=opt[stage]
    edge=setting.get('edge')
    target=[round(t*edge/max(size)) for t in size] if edge else None
    items=treatments(src,lab/stage/'maps',support,controls,opt)
    rect=footprint(view)[0]
    folder=capture(src,lab/stage,view,items,rect,setting['seed'],setting['samples'],
                   conditions=((False,False),),target=target)
    a,b,c,d=rect
    images=np.stack([load_rgb(folder/f'{i:03d}.png',size)[b:d,a:c] for i in range(len(items))])
    return folder,items,images


def calibrate(src,lab,view,support,opt=OPT):
    grid=np.vstack((np.zeros((1,5)),np.eye(5)))
    values=np.repeat(grid[:,None],2,axis=1)
    place,_,images=exposures(src,lab,view,support,values,'calibration',opt)
    (a,b,c,d),masks,held,px=footprint(view)
    goal=view['rgb'][b:d,a:c].astype('f')/255.
    x,report=[],[]
    for field in masks:
        mask=(field['delta']+field['rim']*.48+field['wide']*.105)*(~held)
        z,proof=estimate(goal,images[0],images[1:]-images[0],mask,opt)
        x.append(z)
        report.append(proof)
    write(lab/'inversion.json',dict(controls=x,response=report,parameters=opt,source=digest(src/'portrait.blend'),
                      location=place.relative_to(lab).as_posix(),sha=digest(place/'series.json')))
    print('Nasal fit',x,report,flush=True)
    return np.array(x)


def score(goal,render,masks,held,px):
    import cv2 as cv
    from .transport import LUMA
    lab=lambda x:cv.cvtColor(x.astype('f'),cv.COLOR_RGB2LAB)
    delta=np.linalg.norm(lab(goal)-lab(render),axis=2)
    diff=(goal-render)@LUMA
    dx=np.abs(np.diff(diff,axis=1))
    dy=np.abs(np.diff(diff,axis=0))
    records={}
    for part,sample in (('fit',~held),('held',held)):
        rows=[]
        for m in masks:
            if min((sample*v).sum() for v in m.values())<24.*min(1.,px*px):
                raise ValueError('Insufficient alar measurements')
            zones={k:float(np.average(delta,weights=sample*v)) for k,v in m.items()}
            w=(m['delta']+.55*m['rim']+.11*m['wide'])*sample
            edge=(np.average(dx,weights=np.minimum(w[:,1:],w[:,:-1]))+
                  np.average(dy,weights=np.minimum(w[1:],w[:-1])))*.5
            light=float(np.average(abs(diff),weights=w))
            loss=zones['delta']*.017+zones['rim']*.012+zones['wide']*.009+light+1.16*edge
            rows.append(dict(zones,light=light,edge=float(edge),loss=float(loss)))
        records[part]=rows
    return records


def choose(rows):
    return min(range(len(rows)),key=lambda i:sum(t['loss'] for t in rows[i]['fit']))


def recipes(levels,opt=OPT):
    plans=[np.minimum(np.asarray(opt['maximum']),levels*[v,v,r,r,f]) for v,r,f in opt['doses']]
    return np.unique(np.stack(plans),axis=0)


def study(src,lab,view,opt=OPT):
    support=sites(src,opt)
    x=calibrate(src,lab,view,support,opt)
    controls=recipes(x,opt)
    if len(controls)<2:
        raise ValueError('No distinguishable nasal response')
    (a,b,c,d),m,h,px=footprint(view)
    goal=view['rgb'][b:d,a:c].astype('f')/255.
    def compare(stage,trials):
        place,labels,images=exposures(src,lab,view,support,trials,stage,opt)
        rows=[score(goal,v,m,h,px) for v in images]
        i=choose(rows)
        status=bool(i and better(rows[0],rows[i],opt))
        print(stage,i,status,np.round([[(v['loss'],v['delta']) for v in sample['held']] for sample in rows],5),flush=True)
        write(lab/(stage+'.json'),dict(location=place.relative_to(lab).as_posix(),sha=digest(place/'series.json'),
                index=i,accepted=status,scores=rows,controls=trials))
        return i,status,labels[i]
    index,ok,pick=compare('screen',controls)
    result=dict(source=digest(src/'portrait.blend'),estimate=digest(lab/'inversion.json'),
             screen=digest(lab/'screen.json'),choice=index,treatment=pick,qualified=False)
    if index:
        pair=controls[[0,index]]
        _,repeated,_=compare('verification',pair)
        result.update(verification=digest(lab/'verification.json'))
        if ok and repeated:
            _,high,_=compare('large',pair)
            result.update(large=digest(lab/'large.json'),qualified=high)
    write(lab/'decision.json',result)
    print('Nose decision',index,result['qualified'])
    return result
