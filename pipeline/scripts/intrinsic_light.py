"""Evaluate independent neural illumination estimates without generating subject features."""
from pathlib import Path
import os,sys
import cv2 as cv
import numpy as np
from scipy.optimize import lsq_linear
from .common import ROOT,MODELS,CP,CONFIG,read,write,CACHE,REPORT,digest
from .regions import blur,linear,srgb,safe_skin,masks,smooth
from .generate_textures import png
from .runtime import execute
from .bootstrap import fetch
from .analyze_photos import selected
from .feedback import load_rgb

TARGET=CP/'11_illumination'


def calibrate(albedo,shading,residual,observed,support):
    """Fit channel-wise nonnegative scale under sparse saturations and glints."""
    active=(support>.025)&np.isfinite(observed*shading*residual*albedo).all(axis=2)
    if active.sum()<360:
        raise ValueError('Insufficient finite support for intrinsic decomposition')
    w=support[active][::7]
    x=(albedo[active]*shading[active])[::7].astype(float)
    z=residual[active][::7].astype(float)
    y=observed[active][::7].astype(float)
    diffuse=[]
    glossy=[]
    errors=[]
    for i in range(3):
        matrix=np.column_stack([x[:,i],z[:,i]])
        if np.std(matrix[:,0])<1.e-4:
            raise ValueError('Degenerate lighting field')
        confidence=w.copy()
        for _ in range(9):
            amp=np.sqrt(confidence)
            d,k=lsq_linear(matrix*amp[:,None],y[:,i]*amp,bounds=([.005,0.],[80.,40.])).x
            error=np.abs(matrix@[d,k]-y[:,i])
            sigma=max(.0035,np.median(error)*1.82)
            confidence=w/(1.+(error/(2.*sigma))**2)
        diffuse.append(d)
        glossy.append(k)
        errors.append(error)
    error=np.stack(errors,axis=-1)
    return np.array(diffuse),np.array(glossy),dict(median_abs=float(np.median(error)),
        p90_abs=float(np.percentile(error,90)),inlier_fraction=float((error<.052).mean()))


def low_band(field,trust,width):
    base=blur(trust,width)
    if field.ndim==3:
        trust=trust[:,:,None]
        base=base[:,:,None]
    return blur(field*trust,width)/np.maximum(.24,base)


def prepare(name='iid'):
    conf=read(ROOT/'configs'/(name+'-weights.json'))
    target=MODELS/conf['name']
    for key,checksum in conf['files'].items():
        path=target/key
        path.parent.mkdir(exist_ok=True,parents=True)
        url=conf['url']+key
        if name in ('normal','appearance') and not path.exists():
            shared=MODELS/read(ROOT/'configs/iid-weights.json')['name']/key
            if shared.is_file() and digest(shared)==checksum:
                try:
                    os.link(shared,path)
                except OSError:
                    import shutil
                    shutil.copyfile(shared,path)
        fetch(path,checksum,url,url+'?download=true')
    return target


def backends(spec,host,architectures):
    selected=spec.get('device','auto').lower()
    if host.upper()=='CPU' or selected=='cpu':
        return ['cpu']
    if selected=='auto' and any(code in ' '.join(architectures) for code in spec.get('cpu_only_arches',[])):
        return ['cpu']
    return ['auto','cpu']


def compute(view,folder,work=TARGET,variant='iid'):
    req=ROOT/'requirements-lighting.txt'
    deps=ROOT/'.tools/iid'
    python=os.getenv('PORTRAIT_TORCH_PYTHON','/usr/bin/python3')
    if not (deps/'diffusers/__init__.py').is_file() and os.environ.get('PORTRAIT_OFFLINE')!='1':
        execute(['uv','pip','install','--python',python,'--target',deps,'--no-deps','-r',req],
                work/'deps.log','local-iid')
    target=prepare(variant)
    pyenv=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',PYTHONPATH=str(deps),
        TOKENIZERS_PARALLELISM='false')
    # Process the observed subject and the matched render at identical scales.
    # Cameras and the working registration are frozen for this diagnostic.
    w,h=view['rgb'].shape[1::-1]
    rgb=view['rgb']
    compare=cv.resize(cv.imread(str(folder/'matched.png')),(w,h),interpolation=cv.INTER_AREA)
    pts=view['pts']
    cx,cy=pts[168,:2]
    width=view['row']['face_width_px']
    rect=[max(0,int(cx-.71*width)),max(0,int(cy-.815*width)),
          min(w,int(cx+.71*width)),min(h,int(pts[152,1]+.147*width))]
    x0,y0,x1,y1=rect
    if min(x1-x0,y1-y0)<98:
        raise ValueError('Not enough data to infer lighting')
    for key,part in [('observed',rgb[:,:,::-1]),('rendered',compare)]:
        cv.imwrite(str(work/(key+'.png')),part[y0:y1,x0:x1])
    write(work/'inputs.json',dict(rect=rect,version=folder.name,
        rgb=digest(work/'observed.png'),render=digest(work/'rendered.png')))
    host=read(REPORT/'environment.json')
    device_option=os.getenv('PORTRAIT_DEVICE',host['render']['cycles'])
    from .vision_tasks import traits
    opts=CONFIG[traits(target.name)[0]]
    for device in backends(opts,device_option,host.get('rocminfo',[])):
        try:
            execute([python,'-u',ROOT/'scripts/neural_iid.py',target,work,device],
                     work/('network-'+device+'.log'),variant+'-'+device,pyenv)
            break
        except RuntimeError:
            if device=='cpu':
                raise


def summarize(view):
    """Require consistency with the measured image before using broad light priors."""
    info=read(TARGET/'inputs.json')
    x0,y0,x1,y1=info['rect']
    support=safe_skin(masks(view),view['row']['face_width_px']/710.)[y0:y1,x0:x1]
    scale=view['row']['face_width_px']/710.
    summary={}
    for name in ['observed','rendered']:
        rgb=linear(load_rgb(TARGET/(name+'.png')))
        albedo_samples=[]
        shading_samples=[]
        residual_samples=[]
        table=[]
        for i in range(len(CONFIG['iid']['resolutions'])):
            x=np.load(TARGET/f'{name}_{i}.npy').astype('f')
            a,s,r=x
            d,k,err=calibrate(a,s,r,rgb,support)
            measured=(support>.60)
            table.append(dict(**err,diffuse=d,glossy=k,
                albedo_median=np.median(a[measured],axis=0),
                shading_median=np.median(s[measured],axis=0),
                residual_median=np.median(r[measured],axis=0)))
            albedo_samples.append(a)
            shading_samples.append(s*d.astype('f'))
            residual_samples.append(r*k.astype('f'))
        A,S,R=(np.median(data,axis=0) for data in [albedo_samples,shading_samples,residual_samples])
        recon=A*S+R
        outlier=abs(recon-rgb).mean(2)
        sigma=np.std(shading_samples,axis=0).mean(2)
        rel=sigma/np.maximum(.067,S.mean(2))
        trust=(support/(1.+(rel/.32)**2)/(1.+(outlier/.089)**2)).astype('f')
        region=support>.6
        error=np.median(outlier[region])
        coverage=np.mean(trust[region]>.49)
        for label,layer in [('albedo',A),('shading',S*.48),('residual',R),('reconstruction',recon)]:
            png(TARGET/(name+'_'+label+'.png'),srgb(layer),16)
        png(TARGET/(name+'_trust.png'),trust)
        np.savez(TARGET/(name+'.npz'),albedo=A,shading=S,residual=R,confidence=trust)
        summary[name]=dict(estimates=table,median_abs_linear_rgb=error,
                          median_relative_dispersion=np.median(rel[region]),trusted_skin_fraction=coverage)
    summary['compatible']=all(row['median_abs_linear_rgb']<.085 and row['trusted_skin_fraction']>.26
                              for row in summary.values())
    summary.update(reason='Use lighting only at high-confidence spatial scales. The network is trained on indoor synthetic scenes, not face scans.',
                parent=info['version'])
    write(TARGET/'calibration.json',summary)
    return summary


def main(folder=None):
    TARGET.mkdir(exist_ok=True)
    if folder is None:
        folder=CP/'feedback'/'p11_lateral'
    try:
        if not CONFIG['iid'].get('enabled'):
            raise ValueError('Disabled in configuration')
        view=selected()[0]
        compute(view,folder)
        result=summarize(view)
    except (OSError,RuntimeError,ValueError,ImportError) as exc:
        result=dict(compatible=False,reason=str(exc),fallback='Use the calibrated Cycles light probes.',parent=folder.name)
        write(TARGET/'calibration.json',result)
    print(result,flush=True)
    return result


if __name__=='__main__':
    main()
