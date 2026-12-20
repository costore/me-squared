"""Measure detector sensitivity using paired similarity transforms of the same view.

No embeddings are exported. The jitter diagnostic does not provide new camera views.
"""
import cv2 as cv
import numpy as np
from .common import MODELS,ROOT,CP,digest,read,write

OPT=read(ROOT/'configs/stability.json')


def transform(size,p):
    w,h=size
    scale,angle,tx,ty=p
    af=cv.getRotationMatrix2D(((w-1)*.5,(h-1)*.5),angle,scale)
    af[:,2]+=[w*tx,h*ty]
    return af


def restore(points,affine):
    a=cv.invertAffineTransform(affine)
    dst=points.copy().astype(float)
    dst[:,:2]=points[:,:2]@a[:,:2].T+a[:,2]
    dst[:,2]*=np.linalg.norm(a[0,:2])
    return dst


def displacement(original,current):
    if original.shape!=current.shape or original.ndim!=3:
        raise ValueError('Paired detections required')
    d=(current-original)[:,:,:2]
    shift=d.mean(0)
    noise=np.sqrt(np.mean(np.sum((d-shift)**2,axis=-1),axis=0))
    return dict(systematic=shift,jitter=noise)


def describe(values):
    a=np.asarray(values,float)
    if a.ndim!=1 or not a.size or not np.isfinite(a).all():
        raise ValueError('Unreliable or missing diagnostics')
    return dict(n=a.size,min=a.min(),max=a.max(),q10=np.percentile(a,10),q90=np.percentile(a,90),
                median=np.median(a),mean=a.mean(),std=a.std())


def observe(image,model,recognizer,opt):
    from .analyze_photos import landmarks
    size=image.shape[1::-1]
    def extract(pts):
        q=pts[:,:2]
        indices=[468,473,1,61,291]
        box=np.r_[q.min(0),np.ptp(q,axis=0),q[indices].ravel()].astype('f')
        crop=recognizer.alignCrop(cv.cvtColor(image,cv.COLOR_RGB2BGR),box)
        value=recognizer.feature(crop).ravel().copy().astype(float)
        return value/np.linalg.norm(value)
    points={}
    descriptors={}
    for i,probe in enumerate(opt['probes']):
        a=transform(size,probe)
        perturbed=cv.warpAffine(image,a,size,flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
        try:
            raw,_,_,_=landmarks(perturbed,model)
        except ValueError:
            continue
        restored=restore(raw,a)
        points[i]=restored
        descriptors[i]=extract(restored)
    return points,descriptors


def paired(a,b,opt):
    from .evaluate import landmarks_error,proportions
    valid=sorted(a[0].keys()&b[0].keys())
    if len(valid)<opt['minimum']:
        raise ValueError('Insufficient valid paired observations')
    photo,render=[np.stack([s[0][i] for i in valid]) for s in [a,b]]
    details=displacement(photo,render)
    features=[a[1][i]@b[1][i] for i in valid]
    observations=[landmarks_error(u,v) for u,v in zip(photo,render)]
    errors={k:describe([m[k] for m in observations]) for k in observations[0]}
    consensus=[np.median(p,axis=0) for p in (photo,render)]
    shift=details['systematic']
    data=dict(pairs=len(valid),tested=len(opt['probes']),identity=describe(features),
       landmarks=errors,mean_displacement_px=np.linalg.norm(shift,axis=1).mean(),
       mean_jitter_px=np.mean(details['jitter']),consensus=landmarks_error(*consensus),
       ratios=proportions(*consensus),valid=valid,
       observed=[dict(index=i,sface=v,landmarks=r['mean_px']) for i,v,r in zip(valid,features,observations)])
    return data,details


def compare(paths,folder,opt=OPT):
    from .analyze_photos import detector,selected
    cv.setNumThreads(4)
    view=selected()[0]
    src=view['rgb']
    folder.mkdir(exist_ok=True,parents=True)
    record=folder/'stability.json'
    spec=dict(inputs={k:digest(v) for k,v in paths.items()},settings=opt,
               photo=view['row']['sha256'],weights={k:digest(MODELS/k) for k in
                ['face_landmarker.task','face_recognition_sface_2021dec.onnx']})
    if record.exists() and read(record)['spec']==spec:
        result=read(record)
    else:
        result=dict(spec=spec,runs={},method='Source and render transformed identically, MediaPipe detections mapped back to the native view. Original pixels used for each SFace crop. Quantiles of sensitivity, not confidence intervals or independent camera views.')
    detector_sf=cv.FaceRecognizerSF.create(str(MODELS/'face_recognition_sface_2021dec.onnx'),'')
    with detector() as model:
        a=observe(src,model,detector_sf,opt)
        for key,path in paths.items():
            report=folder/(key+'.npz')
            if key not in result['runs'] or not report.is_file():
                frame=cv.imread(str(path),cv.IMREAD_COLOR)
                if frame is None:
                    raise ValueError('No reference render')
                image=cv.cvtColor(cv.resize(frame,src.shape[1::-1],interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)
                b=observe(image,model,detector_sf,opt)
                row,field=paired(a,b,opt)
                result['runs'][key]=row
                np.savez_compressed(report,**field)
                print(key,'Median',row['identity']['median'],'error',row['landmarks']['mean_px']['median'],
                       'jitter',row['mean_jitter_px'],flush=True)
                write(record,result)
    return result
