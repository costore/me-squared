"""Model rectangular luminaires with a smooth apron at constant emitted power."""
from pathlib import Path
import numpy as np
from .common import ROOT,REPORT,digest,read,write

OPT=read(ROOT/'configs/diffuser.json')
WORK=ROOT/OPT['location']
REPORTS=REPORT/'studies/diffusion'


def apron(x,margin):
    t=np.clip(np.minimum(x,1.-x)/margin,0.,1.)
    return t*t*t*(10.+t*(-15.+6.*t))


def design(margin,amount):
    if not (0.<margin<=.5 and 0.<=amount<=1.):
        raise ValueError('Invalid diffusion profile')
    # Smoothstep integrates to 1/2. Integrate the marginal second moment using
    # Gauss-Legendre on both polynomial pieces, then expand the emitter to
    # compensate for the reduced width of the center-weighted intensity.
    x,w=np.polynomial.legendre.leggauss(6)
    variance=0.
    for a,b in [(0.,margin),(margin,.5)]:
        t=a+(b-a)*.5*(1.+x)
        f=(1.-amount)+amount*apron(t,margin)/(1.-margin)
        variance+=float((b-a)*np.sum(w*f*(t-.5)**2))
    return dict(scale=max(1.,float((1./(12.*variance))**.5)),boost=1./(1.-margin)**2,
           margin=float(margin),amount=float(amount))


def measured(y):
    if y.ndim!=2 or not np.isfinite(y).all() or min(y.shape)<32 or np.min(y)<-.0005 or y.sum()<1e-4:
        raise ValueError('Invalid optical image')
    h,w=y.shape
    y=y.astype('d')
    y=np.maximum(y,0.)
    total=float(y.sum())
    moments=[]
    falls=[]
    for v in [y.sum(0),y.sum(1)]:
        p=v/total
        t=np.arange(len(p))
        center=float(t@p)
        width=float(((t-center)**2@p)**.5)
        slope=float(np.max(np.abs(np.diff(p)))/p.max())
        moments.append((center,width))
        falls.append(slope)
    return dict(center=[m[0] for m in moments],spread=[m[1] for m in moments],
            falloff=max(falls),flux=total,peak=float(y.max()))


def certify(a,b,guards=OPT['checks']):
    if a.shape!=b.shape:
        raise ValueError('Different mirror scale')
    x,y=measured(a),measured(b)
    def relative(k):
        return float(np.max(abs(np.array(y[k])/x[k]-1.)))
    issue=dict(center_px=float(np.linalg.norm(np.subtract(x['center'],y['center']))),
           spread=relative('spread'),flux_error=relative('flux'),falloff=y['falloff']/x['falloff'])
    return dict(errors=issue,passes=all(issue[k]<=limit for k,limit in guards.items()))


def mirror():
    from .runtime import blender
    from .journal import signature
    lamp=ROOT/'scripts/diffuser_nodes.py'
    build=ROOT/'scripts/probe_mirror_chart.py'
    opts=OPT['bench']
    bank=[design(.2,0.)]+[design(*v) for v in opts['lamps']]
    plan=dict(tests=bank,geometry=opts,shader=digest(lamp),chart=digest(build))
    folder=WORK/'mirror'/signature(None,plan,[])[:16]
    doc=folder/'request.json'
    if not doc.exists():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Changed chart')
    if not (folder/'output.json').is_file():
        blender('Mirror calibration','probe_mirror_chart',doc,log=folder/'cycles.log')
    results=read(folder/'output.json')
    if results['source']!=digest(doc):
        raise ValueError('Outdated mirror chart')
    charts=[]
    for test,source in zip(bank,results['files'],strict=True):
        frame=folder/source['path']
        if (digest(frame)!=source['sha'] or digest(frame.with_suffix('.exr'))!=source['exr']
              or digest(frame.with_suffix('.blend'))!=source['scene']):
            raise ValueError('Different mirror data')
        v=np.load(frame,allow_pickle=False)
        if not charts:
            base=v
        report=measured(v)
        comp=certify(base,v) if charts else None
        charts.append(dict(settings=test,observed=report,result=comp))
        print('Calibrated',test['margin'],test['amount'],comp,flush=True)
    out=folder/'judgement.json'
    write(out,dict(checks=OPT['checks'],settings=digest(doc),measured=digest(folder/'output.json'),
                  experiments=charts))
    if any(not v['result']['passes'] for v in charts[1:]):
        raise ValueError('Measured emitter profile failed its calibration')
    write(REPORTS/'bench.json',dict(source=folder.relative_to(ROOT),reference=digest(out),charts=charts))
    return out


if __name__=='__main__':
    print(mirror())
