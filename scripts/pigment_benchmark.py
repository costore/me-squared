"""Additional offline non-commercial comparison. No default dependency on third-party restricted weights."""
import os,zipfile
from pathlib import Path
import numpy as np
import cv2 as cv
from .common import ROOT,CP,CACHE,REPORT,read,write,digest
from .runtime import execute,graphics_slot
from .bootstrap import fetch
from .feedback import WORK,load_rgb
from .regions import smooth,linear,srgb,masks,blur,inflate,safe_skin
from .generate_textures import png
from .analyze_photos import selected

TARGET=CP/'13_decomposition_test'


def error(target,proposal,valid):
    """Learn the three global scale factors on one subset, test local variations on a second."""
    h,w=valid.shape
    y,x=np.mgrid[:h,:w]
    held=((x//13+3*(y//13))%7==0)
    use=valid>.7
    train=use&~held
    test=use&held
    if min(train.sum(),test.sum())<100:
        raise ValueError('Not enough overlapping texels')
    delta=np.log(np.maximum(.003,proposal)/np.maximum(.003,target))
    bias=np.median(delta[train],axis=0)
    delta-=bias
    field=blur(delta*valid[:,:,None],12.)/np.maximum(.015,blur(valid,12.)[:,:,None])
    color=delta[test]-delta[test].mean(1,keepdims=True)
    return dict(test_pixels=int(test.sum()),scale=np.exp(-bias),log_error=abs(delta[test]).mean(),
         broad_log_error=abs(field[test]).mean(),tint_error=abs(color).mean(),
         log_p90=np.percentile(abs(delta[test]),90))


def download(settings):
    path=CACHE/'research'
    source=path/'split'
    source.mkdir(parents=True,exist_ok=True)
    for key,sha in settings['files'].items():
        dest=source/key
        dest.parent.mkdir(exist_ok=True)
        fetch(dest,sha,settings['source']+key)
    for name,sha in settings['layers'].items():
        file=source/name
        if file.is_file() and digest(file)==sha:
            continue
        blob=path/'split.download'
        fetch(blob,settings['sha256'],settings['address'])
        with zipfile.ZipFile(blob) as z:
            layer=z.getinfo('model_files/'+name)
            if layer.file_size>200_000_000 or Path(name).name!=name:
                raise ValueError('Unexpected submodel')
            file.write_bytes(z.read(layer))
        if digest(file)!=sha:
            raise ValueError('Bad weight digest')
    return source


def prepare(view,parameters,extra):
    from .intrinsic_light import TARGET as prior
    from .dermal_solver import continuation
    h,w=view['rgb'].shape[:2]
    ms=masks(view)
    px=view['row']['face_width_px']/710.
    face=np.isin(view['seg'],[3,5]).astype('uint8')
    hull=np.zeros_like(face)
    hull=cv.fillConvexPoly(hull,cv.convexHull(cv.findNonZero(face)),1)
    face=cv.erode(hull,cv.getStructuringElement(cv.MORPH_ELLIPSE,(int(37*px)|1,)*2))
    eyes=inflate(ms['eyes'],11.*px)
    support=face*(1.-eyes)*(1.-ms['scalp'])
    support=(support>.63).astype('f')
    center=view['pts'][168,:2]+np.array([.0,111.*px])
    half=min(620.*px,*center,w-center[0],h-center[1])
    x,y=np.floor(center-half).astype(int)
    n=int(2*half)
    area=np.s_[y:y+n,x:x+n]
    source=read(prior/'inputs.json')['version']
    jobs=['observed',source]+[k for k in extra if k!=source]
    entries=[]
    for key in jobs:
        im=view['rgb'].astype('f')/255. if key=='observed' else load_rgb(WORK/key/'matched.png',(w,h))
        field=linear(im[area])
        guard=np.clip(1.-inflate(ms['frame'][area],3.25*px),0.,1.)
        field=continuation(field,guard,px)
        for size in parameters['sizes']:
            shape=size,size
            a=cv.resize(field,shape,interpolation=cv.INTER_AREA)
            b=cv.resize(support[area],shape,interpolation=cv.INTER_NEAREST)
            data=np.dstack([a,b]).astype('f')
            label=key+'_'+str(size)
            np.save(TARGET/(label+'.npy'),data)
            entries.append(dict(key=label,size=size,source=key,hash=digest(TARGET/(label+'.npy'))))
    write(TARGET/'requests.json',entries)
    write(TARGET/'roi.json',dict(x=x,y=y,size=n,folder=source,extra=extra))
    return jobs


def inspect(view,jobs,opts):
    from .intrinsic_light import TARGET as prior
    from .reflectance import reprojection
    roi=read(TARGET/'roi.json')
    x,y,n=roi['x'],roi['y'],roi['size']
    sl=np.s_[y:y+n,x:x+n]
    valid=safe_skin(masks(view),view['row']['face_width_px']/710.)
    report={}
    a,b,c,d=read(prior/'inputs.json')['rect']
    for key in jobs:
        results=[]
        for size in opts['sizes']:
            with np.load(TARGET/(key+'_'+str(size)+'.npz')) as file:
                results.append({name:cv.resize(data,(n,n)) for name,data in file.items()})
        pooled={name:np.median(np.stack([k[name] for k in results],0),0) for name in results[0]}
        np.savez(TARGET/(key+'.npz'),**pooled)
        support=valid[sl]*(pooled['albedo'].mean(2)>.03)
        for name,im in pooled.items():
            png(TARGET/(key+'_'+name+'.png'),(im+1.)*.5 if name=='normal' else srgb(np.clip(im,0.,1.)))
        ref=view['rgb'].astype('f')/255. if key=='observed' else load_rgb(WORK/key/'matched.png',valid.shape[1::-1])
        estimate=pooled['face']
        discrepancy=abs(estimate-linear(ref[sl]))[support>.72]
        record=dict(median_linear_absolute_error=np.median(discrepancy),mean=np.mean(discrepancy),
                    p90=np.percentile(discrepancy,90))
        if key!='observed':
            gt,visible=reprojection(WORK/key)
            support*=visible[sl]
            if key==roi['folder']:
                old=np.zeros_like(gt)
                old[b:d,a:c]=np.load(prior/'rendered.npz')['albedo']
                support*=old[sl].mean(2)>.02
                record['marigold']=error(linear(gt[sl]),old[sl],support)
            record['split']=error(linear(gt[sl]),pooled['albedo'],support)
        report[key]=record
    write(TARGET/'comparison.json',dict(sampling='Known material on reprojected render, same uncertain geometry. Not measured skin albedo.',
        settings=opts,results=report,default_pipeline_dependency=False))
    print(report,flush=True)


def main():
    import sys
    cv.setNumThreads(6)
    opts=read(ROOT/'configs/split-study.json')
    TARGET.mkdir(exist_ok=True)
    cache=download(opts)
    view=selected()[0]
    jobs=prepare(view,opts,sys.argv[1:])
    device=os.environ.get('PORTRAIT_DEVICE',read(REPORT/'environment.json')['render']['cycles'])
    interpreter=os.environ.get('PORTRAIT_TORCH_PYTHON','/usr/bin/python3')
    for tag in (['auto','cpu'] if device.upper()=='HIP' and opts['device']=='auto' else ['cpu']):
        try:
            with graphics_slot():
                execute([interpreter,'-u',ROOT/'scripts/neural_split.py',cache,TARGET,tag],
                        TARGET/('comparison-'+tag+'.log'),'split-'+tag,
                        dict(os.environ,HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1'))
            break
        except RuntimeError:
            if tag=='cpu':
                raise
    inspect(view,jobs,opts)


if __name__=='__main__':
    main()
