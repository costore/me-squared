"""Isolate the effects of incident light, spectacle optics and fitted skin pigment."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
from itertools import product
import numpy as np
import cv2 as cv
from .common import ROOT,REPORT,read,write,digest
from .regions import linear
from .journal import signature

OPT=read(ROOT/'configs/spectacle-exposure.json')
PAGE=REPORT/'studies/daylight'
NAMES=('room','spectacles','pigment')


def conditions():
    return {'_'.join(('hdr' if r else 'studio','frame' if g else 'bare','skin' if p else 'constant')):(r,g,p)
                    for r,g,p in product(range(2),repeat=3)}


def effects(values):
    """Saturated factorial model in stops with bare studio and constant pigment as origin."""
    design=conditions()
    if set(values)!=set(design) or any(not np.isfinite(x) or x<=0 for x in values.values()):
        raise ValueError('Incomplete positive irradiance data')
    x=np.asarray(list(design.values()))
    a=np.array([np.prod(x[:,np.flatnonzero(k)],axis=1) for k in x]).T
    fit=np.linalg.solve(a,np.log2([values[n] for n in design]))
    labels=['_'.join(NAMES[j] for j in np.flatnonzero(k)) or 'intercept' for k in x]
    return dict(zip(labels,fit.tolist()))


def decode(samples,meta):
    if samples.ndim!=3 or samples.shape[2]!=3 or samples.dtype!=np.uint16 or not 0.<meta['gamma']<3.:
        raise ValueError('Expected registered 16 bit display image')
    return linear((samples.astype('f')/65535.)**meta['gamma'])/(2.**meta['exposure'])


def compute(file,rect):
    a,b,c,d=OPT['bounds']
    image=cv.imread(str(file),cv.IMREAD_UNCHANGED)
    if (image is None or not np.isfinite(image).all() or image.dtype!=np.float32
            or image.shape!=(d-b,c-a,3)):
        raise ValueError('Native EXR required')
    y=image@np.array([.0722,.7152,.2126])
    out={}
    for area,(i,j,k,l) in rect.items():
        if not (a<=i<k<=c and b<=j<l<=d):
            raise ValueError('Outside capture')
        out[area]=float(np.median(y[j-b:l-b,i-a:k-a]))
    return out


def expose(proof,base,label,frame,pigment):
    from .runtime import blender
    src=ROOT/proof['source']
    info=read(src/'exposure.json')
    model=src/'portrait.blend'
    if info['model']!=digest(model) or proof['inputs']['exposure']!=digest(src/'exposure.json'):
        raise ValueError('Modified study input')
    plan=dict(pose=info['state'],model=info['model'],worker=digest(ROOT/'scripts/probe_spectacle_exposure.py'),
        visibility=digest(ROOT/'scripts/probe_ambient_portrait.py'),label=label,frame=bool(frame),
        pigment=bool(pigment),color=read(REPORT/'skin.json')['median_linear_rgb'],settings=OPT)
    folder=base/(label+'-'+signature(None,plan,[])[:12])
    doc=folder/'spec.json'
    if not doc.is_file():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Setting changed')
    if not (folder/'result.json').exists():
        blender('Separate optics '+label,'probe_spectacle_exposure',doc,file=model,log=folder/'cycles.log')
    rec=read(folder/'result.json')
    if rec['spec']!=digest(doc) or any(digest(folder/name)!=h for name,h in rec['files'].items()):
        raise ValueError('Unregistered response')
    measured=compute(folder/'scene.exr',OPT['boxes'])
    write(folder/'irradiance.json',measured)
    return dict(source=folder.relative_to(ROOT),entry=digest(folder/'result.json'),meters=measured)


def run():
    report=read(PAGE/'response.json')
    inputs=[report['control'],report['checks'][OPT['room']]['corrected']]
    base=(ROOT/inputs[0]['source']).parent.parent/'separation'
    results={}
    for label,(room,spectacles,pigment) in conditions().items():
        row=expose(inputs[room],base,label,spectacles,pigment)
        results[label]=row
        print(label,[round(q,4) for q in row['meters'].values()],flush=True)
    records={k:effects({n:r['meters'][k] for n,r in results.items()}) for k in OPT['boxes']}
    write(PAGE/'separation.json',dict(source=digest(PAGE/'response.json'),settings=OPT,inputs=results,
                                    stops=records,origin='studio_bare_constant'))
    return records


if __name__=='__main__':
    run()
