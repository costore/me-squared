"""Optimise an actual Cycles aperture for visible cheek and refracted iris.

Blender can import the optical routines with only NumPy. OpenCV is used
by the separate validation step on full-resolution 16-bit crops.
"""
import numpy as np
from .common import ROOT, read

OPT=read(ROOT/'configs/macro-focus.json')


def coc(z,plane,lens_mm,f_stop,width):
    """Diameter of the geometric defocus footprint, horizontal 36 mm camera gate."""
    return (lens_mm*.001/f_stop)*(width*lens_mm/36.)*abs(1./np.asarray(z)-1./plane)


def conjugate(position,angle):
    """Virtual depth of a surface point seen through the anterior cornea.

    A lateral pupil offset t changes the ray slope by -t/z. Minimize the
    squared spot on the refracted tangent plane for both aperture axes.
    """
    denominator=np.sum(angle*position)
    if not np.isfinite(denominator) or denominator<=1.e-10:
        return None
    return float(np.sum(angle*angle)/denominator)


def percentile(x,w,p):
    idx=np.argsort(x)
    return float(np.interp(p,np.cumsum(w[idx])/w.sum(),x[idx]))


def focus(z,w,initial,lens,fstop,width,choices):
    z,w=map(np.asarray,(z,w))
    use=(z>.08)&(z<.63)&np.isfinite(w)&(w>0.)
    if use.sum()<16 or not choices:
        raise ValueError('Not enough visible depth samples')
    z,w=z[use],w[use]
    w=w/w.sum()
    def grade(plane,stop):
        d=coc(z,plane,lens,stop,width)
        area=(1.-np.exp(-.5*(d/3.7)**2))+.278*np.log1p((d/4.52)**2)
        return float(w@area+.082*(stop/fstop-1.)**2+.018*(stop/fstop-1.))
    def result(plane,stop):
        d=coc(z,plane,lens,stop,width)
        return dict(focus_m=float(plane),f_stop=stop,median_px=percentile(d,w,.50),
                   p85_px=percentile(d,w,.85),fraction_3px=min(1.,float(w@(d<=3.))),cost=grade(plane,stop))
    span=np.linspace(percentile(z,w,.025),percentile(z,w,.975),177)
    _,t,s=min([(grade(initial,fstop),initial,fstop)]+
              [(grade(t,s),t,s) for s in choices for t in span])
    baseline=result(initial,fstop)
    return dict(result(t,s),baseline=baseline,baseline_median_px=baseline['median_px'],
                samples=int(len(z)),effective_mass=1./np.sum(w*w))


def evaluate_pair(a,b,test):
    """Compare reproducible spatial frequencies to two independent pinhole exposures."""
    import cv2 as cv
    def highpass(x):
        y=np.asarray(x,dtype='d')
        return [(cv.GaussianBlur(y,(0,0),i)-cv.GaussianBlur(y,(0,0),j))[8:-8,8:-8]
                 for i,j in ((.79,2.28),(2.28,5.94),(5.94,12.75))]
    def compare(x,y,t):
        avg=lambda a:np.mean(a,dtype='d')
        base=.5*(x+y)
        common=max(1.e-12,avg(x*y))
        power=max(1.e-12,avg(t*t))
        dot=avg(base*t)
        return dict(signal=common,coherence=common/np.sqrt(max(1.e-22,avg(x*x)*avg(y*y))),
                 correlated=dot/common,uncorrelated=max(.0,power-dot**2/common)/common,
                 cost=(avg((base-t)**2)+1e-12)/(common+1e-7))
    data=[compare(*values) for values in zip(*map(highpass,(a,b,test)),strict=True)]
    importance=np.array([.47,.35,.18])*np.clip([d['coherence'] for d in data],.001,1.)**2
    if np.sum(importance)<.005:
        raise ValueError('Pinhole crops did not resolve stable detail')
    def mean(key):
        return np.average([d[key] for d in data],weights=importance)
    return dict(bands=data,loss=mean('cost'),correlated=mean('correlated'),
                coherence=mean('coherence'),noise=mean('uncorrelated'))


def select(base,candidate,weight):
    a,b=[np.array([p['loss'] for p in rows]) for rows in (base,candidate)]
    return bool(np.all(b<=1.145*a+.005) and np.average(b,weights=weight)<.976*np.average(a,weights=weight))


def iris_plane(cam,axis,sight,cap,iris,lids,ior):
    from .trace_reflection import refract
    def trace(p,d,check=False):
        ray=d.normalized()
        col=cap.hit(p,ray)
        if col is None:
            return None
        start,normal,distance=col
        if check and lids.ray_cast(p,ray,max(.0,distance-1.e-5))[0] is not None:
            return None
        direction=refract(ray,normal,1./ior)
        return iris.ray_cast(start,direction,.009)[0] if direction is not None else None
    centre=trace(cam,sight,True)
    if centre is None:
        return None
    # Difference rays with the same central conjugate at the estimated
    # iris depth. A free translation of the ray origin crosses triangle
    # boundaries and subtracts two nearly equal large shape derivatives.
    axial=(centre-cam).dot(sight)/sight.length_squared
    jac=[]
    for shift in [True,False]:
        pair=[]
        dt=.0012 if shift else .000118
        for d in axis:
            ends=[]
            for sense in [-1.,1.]:
                delta=sense*dt*d
                point=trace(cam+delta,sight-delta/axial) if shift else trace(cam,sight+delta)
                if point is None:
                    return None
                ends.append(point)
            pair.append((ends[1]-ends[0])/(2.*dt))
        jac.append(np.array(pair))
    return conjugate(jac[0]+jac[1]/axial,jac[1])


def survey(views=('skin','eye'),opt=OPT):
    """Collect distances along the camera axis rather than lengths of oblique rays."""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from .probe_glass import Optic,index,MAIN
    head=bpy.data.objects[MAIN]
    if not head.matrix_world.is_identity:
        surface=index(head,True)
    else:
        surface=BVHTree.FromObject(head,bpy.context.evaluated_depsgraph_get())
    if 'eye' in views:
        cap=Optic(bpy.data.objects['Cornea.R'])
        iris=index(bpy.data.objects['Iris.R'])
    output={}
    for view in views:
        camera=bpy.data.objects['Portrait • '+view]
        origin=camera.matrix_world.translation
        q=camera.matrix_world.to_quaternion()
        x,y,forward=[q@Vector(v) for v in [(1.,0.,0.),(0.,1.,0.),(0.,0.,-1.)]]
        lens=camera.data.lens
        scale=36./lens
        collected=[]
        def survey_at(u,v):
            d=forward+scale*(x*u-y*v)
            if view=='eye':
                t=iris_plane(origin,[x,y],d,cap,iris,surface,opt['ior'])
                if t is not None and .11<t<.4:
                    collected.append((t,1.,u,v))
            else:
                p,n,_,_=surface.ray_cast(origin,d)
                if p is not None:
                    r=((u+.001)/.237)**2+((v-.007)/.169)**2
                    trust=np.exp(-.88*r)*max(.0,-n.dot(d.normalized()))
                    collected.append(((p-origin).dot(forward),trust,u,v))
        if view=='eye':
            for u in np.linspace(-.148,.195,91):
                for v in np.linspace(-.081,.129,53):
                    survey_at(u,v)
        else:
            for u in np.linspace(-.384,.361,81):
                for v in np.linspace(-.227,.25,53):
                    survey_at(u,v)
        if len(collected)<16:
            continue
        depths,w,u,v=np.array(collected).T
        dof=camera.data.dof
        settings=focus(depths,w,dof.focus_distance,lens,dof.aperture_fstop,opt['width'],opt[view]['stops'])
        bins=np.linspace(.003,.997,9)
        candidates=bracket(settings,opt[view].get('bracket',[]))
        alternate={}
        for name,spec in candidates.items():
            if name=='candidate':
                continue
            spread=coc(depths,spec['focus_m'],lens,spec['f_stop'],opt['width'])
            alternate[name]=dict(median_px=percentile(spread,w,.5),p85_px=percentile(spread,w,.85),
                                 fraction_3px=float(w[spread<=3.].sum()/w.sum()))
        output[view]=dict(settings,offsets=alternate,depths=[percentile(depths,w,b) for b in bins],
                        median_uv=[percentile(a,w,.5) for a in (u,v)])
    return output


def apply(report):
    import bpy
    for view,entry in report.items():
        cam=bpy.data.objects['Portrait • '+view]
        if 'matrix' in entry:
            from mathutils import Matrix
            from .macro_tilt import validate
            if view!='skin':
                raise ValueError('Unapproved camera rotation')
            cam.matrix_world=Matrix(validate(entry,cam.data.lens).tolist())
        cam.data.dof.focus_distance=entry['focus_m']
        cam.data.dof.aperture_fstop=entry['f_stop']
        cam['focus_samples']=entry['samples']
        cam['focus_description']='Corneal virtual image • iris' if view=='eye' else 'Projected cheek area'
        cam['focus_geometric_blur_px']=entry['median_px']


def bracket(choice,settings):
    options=dict(candidate=choice)
    for i,(amount,stop) in enumerate(settings):
        if not 0.<=amount<=1. or not 1.<=stop<=64.:
            raise ValueError('Unphysical focus bracket')
        near=choice['baseline']['focus_m']
        label='near%d'%i
        option={key:value for key,value in choice.items() if key not in ('cost','offsets')}
        option.update(focus_m=near+amount*(choice['focus_m']-near),f_stop=stop)
        option.update(choice.get('offsets',{}).get(label,{}))
        options[label]=option
    return options


def finished_panel(folder,view,index,opt=OPT):
    """Return a device name only for a whole bracket with verified pixels."""
    from .common import digest
    study=folder/'study.json'
    if not study.is_file():
        return None
    sha=digest(study)
    options=bracket(read(study)['focus'][view],opt[view].get('bracket',[]))
    devices=set()
    for kind in ('point1','point2','incumbent',*options):
        name='%s-%02d-%s'%(view,index,kind)
        path=folder/(name+'.png')
        receipt=path.with_suffix('.json')
        if not path.is_file() or not receipt.is_file():
            return None
        row=read(receipt)
        if row.get('version')!=sha or row.get('name')!=name or row.get('sha')!=digest(path):
            return None
        devices.add(row.get('device'))
    if len(devices)==1 and not devices-{'CPU','GPU'}:
        return devices.pop()
    return None


def verified_focus(folder,sha,views,opt=OPT):
    from .common import digest
    doc=folder/'study.json'
    if not doc.is_file():
        return False
    plan=read(doc)
    return bool(plan.get('version')==sha and plan.get('script')==digest(ROOT/'scripts/macro_focus.py')
             and plan.get('options')==opt and views and all(
                 label in plan['focus'] and opt[label]['crops'] and
                 all(finished_panel(folder,label,i,opt) for i in range(len(opt[label]['crops'])))
                 for label in views))


def confirm(folder,view,opt=OPT):
    import cv2 as cv
    from .common import digest
    meta=folder/'study.json'
    plan=read(meta)
    if plan['options']!=opt:
        raise ValueError('Changed aperture study')
    choice=plan['focus'][view]
    candidates=bracket(choice,opt[view].get('bracket',[]))
    def verified(i,kind):
        box=opt[view]['crops'][i]
        name='%s-%02d-%s'%(view,i,kind)
        path=folder/(name+'.png')
        receipt=read(path.with_suffix('.json'))
        seed=opt['seed']+dict(point1=0,point2=2267).get(kind,547)
        setting=candidates.get(kind,choice['baseline'])
        if (receipt['version']!=digest(meta) or receipt['sha']!=digest(path)
            or receipt['name']!=name or receipt['seed']!=seed or receipt['dof']!= (not kind.startswith('point'))
            or not np.isclose(receipt['focus_m'],setting['focus_m'],rtol=1.e-6)
            or not np.isclose(receipt['f_stop'],setting['f_stop'],rtol=1.e-6)):
            raise ValueError('Aperture metadata mismatch '+name)
        data=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        if data is None or data.dtype!=np.uint16 or data.shape!=(box[3]-box[1],box[2]-box[0],3):
            raise ValueError('Aperture crop mismatch '+name)
        return cv.cvtColor(data,cv.COLOR_BGR2GRAY)/65535.
    old=[]
    devices=[]
    results={name:[] for name in candidates}
    for i in range(len(opt[view]['crops'])):
        device=finished_panel(folder,view,i,opt)
        if device is None:
            raise ValueError('Aperture device or exposure mismatch')
        devices.append(device)
        a,b,n=[verified(i,k) for k in ('point1','point2','incumbent')]
        old.append(evaluate_pair(a,b,n))
        for name in candidates:
            results[name].append(evaluate_pair(a,b,verified(i,name)))
    w=opt[view]['weights']
    ratios={name:float(np.average([r['loss'] for r in value],weights=w)/
              max(.0000001,np.average([r['loss'] for r in old],weights=w))) for name,value in results.items()}
    ok=[name for name in candidates if select(old,results[name],w)]
    best=min(ok or list(candidates),key=ratios.get)
    return dict(accepted=bool(ok),baseline=old,candidate=results[best],option=best,fit=candidates[best],
                measured_ratio=ratios[best],trials=results,ratios=ratios,devices=devices)


def resolve(base,opt=OPT,render=False):
    from .common import digest,write
    folder=base/'focus'
    meta=base/'selected.json'
    chosen=read(meta)
    source=base/chosen['best']/'portrait.blend'
    views=['eye','skin']
    if render and not verified_focus(folder,digest(source),views,opt):
        from .runtime import blender
        folder.mkdir(exist_ok=True,parents=True)
        blender('Aperture verification','focus_study',folder,*views,file=source,log=folder/'cycles.log')
    plan=read(folder/'study.json')
    if plan['version']!=digest(source) or plan['script']!=digest(ROOT/'scripts/macro_focus.py'):
        raise ValueError('Macro calibration no longer matches selected studio')
    rows={label:confirm(folder,label,opt) for label in views}
    from .sensor_review import evaluate as oriented
    rows['skin']=oriented(folder/'orientation',source,rows['skin'],render=render)
    approved={k:row['fit'] for k,row in rows.items() if row['accepted']}
    selection=dict(best=chosen['best'],profile=chosen['profile'],calibration=digest(meta),
                   results=rows,macro=approved)
    manifest=folder/'selected.json'
    if render:
        write(manifest,selection)
    else:
        actual=read(manifest)
        if actual!=selection:
            # Allow the last few bits of OpenCV reductions to vary across CPUs.
            if ({k:v for k,v in actual.items() if k!='results'}!={k:v for k,v in selection.items() if k!='results'}
                    or any(actual['results'][label]['accepted']!=row['accepted'] or
                    not np.isclose(actual['results'][label]['measured_ratio'],row['measured_ratio'],rtol=1.e-8)
                    for label,row in rows.items())):
                raise ValueError('Unverified macro choice')
    return {name:dict(accepted=r['accepted'],relative=r['measured_ratio']) for name,r in rows.items()}
