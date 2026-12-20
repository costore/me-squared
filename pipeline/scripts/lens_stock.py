"""Quantify independent changes in rim, bevel, optical edge and cast shadow."""
import numpy as np
from .common import ROOT,CP,BLENDER,read,write,digest

OPT=read(ROOT/'configs/lens-stock.json')


def interfaces(quads,n,rings):
    """Two rings at the front and rear of the ground optical edge."""
    v=np.asarray(quads,dtype=int)
    if (v.shape!=((2*rings-1)*n,4) or len(np.unique(v))!=2*rings*n or
            v.min()!=0 or v.max()!=2*rings*n-1):
        raise ValueError('Unknown lens sampling')
    r=v//n
    wall=(r.min(1)==rings-1)&(r.max(1)==rings)
    edge=set()
    for run in v[wall]:
        for a,b in zip(run,np.roll(run,1)):
            if a//n==b//n:
                edge.add(tuple(sorted((int(a),int(b)))))
    if wall.sum()!=n or len(edge)!=2*n:
        raise ValueError('Open or overlapping optical rim')
    return sorted(edge),wall


def sections(xy,source,render,weight,hold,opt=OPT):
    if (source.shape!=render.shape or render.shape!=(len(xy),81) or hold.dtype!=bool or
           not np.isfinite(source).all() or not np.isfinite(render).all() or np.any(weight<0.)):
        raise ValueError('Expected paired registered cuts')
    d=np.linspace(-10.,10.,81)
    y=xy[:,1]
    angle=(y-y.mean())/max(.0001,.5*np.ptp(y))
    cut=opt['vertical']
    result={}
    for label,section in [('upper',angle< -cut),('lower',angle>cut),('sides',abs(angle)<=cut)]:
        result[label]={}
        for name,eligible in [('fit',~hold),('held',hold)]:
            ok=section&eligible
            w=weight[ok]
            if w.sum()<opt['min_support']:
                raise ValueError('Insufficient independent frame arcs')
            def avg(v):
                return float(np.average(v.mean(1),weights=w))
            bands={}
            for band,(lo,hi) in opt['bands'].items():
                keep=(d>=lo)&(d<=hi)
                a=source[ok][:,keep]
                b=render[ok][:,keep]
                bands[band]=dict(mae=avg(abs(a-b)),bias=avg(a-b),source=avg(a),render=avg(b),
                             count=int(ok.sum()),mass=float(w.sum()))
            result[label][name]=bands
    return result


def expose(parent,folder,view,options=OPT):
    import os
    from .wire_profile import layout
    from .waterline import border
    from .runtime import execute
    from .optical_series import check
    setup,_,_,_,rims=layout(parent,view)
    with np.load(parent/'optics.npz') as z:
        dims=list(z['shells'].shape)
    if dims[:2]!=[2,2] or dims[3]!=rims.shape[1]:
        raise ValueError('Unexpected shell layout')
    src=parent/'portrait.blend'
    spec=dict(model=digest(src),resolution=setup['wh'],box=setup['box'],lens_dims=dims,
         trials=[dict(params=key) for key in options['diagnostics']],settings=options,
         seed=options['seed'],samples=options['samples'],border=border(setup['box'],setup['wh']),
         sensor=digest(ROOT/'scripts/probe_lens_stock.py'))
    plan=folder/'plan.json'
    if plan.exists() and read(plan)!=spec:
        raise ValueError('Occupied diagnostic folder')
    write(plan,spec)
    receipt=folder/'series.json'
    if not receipt.exists():
        cmd=[BLENDER,'-b','-t',str(options['threads']),'--factory-startup','--disable-autoexec',src,
            '--python-exit-code','1','-P',ROOT/'scripts/probe_lens_stock.py','--',folder]
        execute(cmd,folder/'cycles.log','Eyewire component study',dict(os.environ,PORTRAIT_DEVICE='CPU'))
    if not check(folder,read(receipt)):
        raise ValueError('Exposures must share a Cycles backend')
    return read(receipt)


def measure(parent,folder,view):
    from .wire_profile import layout,reader
    records=expose(parent,folder,view)
    _,_,camera,_,rims=layout(parent,view)
    profiles,truth,weights,hold,judge=reader(parent,view)
    points=[camera.project(rim) for rim in rims]
    result={}
    for row in records:
        path=folder/('%03d.png'%row['number'])
        trials=profiles(path)
        label=row['geometry']['settings']
        analysis=[sections(xy,t['samples'],exposure,w,h) for xy,t,exposure,w,h in
                  zip(points,truth,trials,weights,hold,strict=True)]
        result[label]=dict(registered=analysis,total=judge(path),image=digest(path))
        print(label,'check',round(result[label]['total']['held']['score'],5),flush=True)
    write(folder/'measured.json',dict(observations=result,source=parent.name,request=digest(folder/'plan.json'),
       scope='Component removals are diagnostic renders only, not publication candidates.'))
    return result


if __name__=='__main__':
    from .analyze_photos import selected
    from .assembly import current
    parent=current()
    measure(parent,CP/'rehearsal/lens-stock'/parent.name/'separation',selected()[0])
