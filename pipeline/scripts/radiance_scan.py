"""Recompute the illumination basis as actual path-traced responses on the intact portrait."""
from . import sky_fit as sky,incident_light as il
from .common import ROOT,OUT,CP,digest,read,write
from .journal import signature
import numpy as np
import cv2 as cv

OPT=read(ROOT/'configs/radiance-scan.json')
PAGE=il.INDEX/'radiance'
WORK=CP/'rehearsal/radiance'


def choose(dirs,weights,size,minimum):
    if (weights.shape!=(len(dirs),3) or not 3<=size<=len(dirs) or weights.min()<0
        or not np.isfinite(weights).all() or not np.isfinite(dirs).all()
        or not np.allclose(np.linalg.norm(dirs[:,:3],axis=1),1.) or minimum<=0.):
        raise ValueError('Invalid angular basis')
    power=weights.mean(axis=1)
    used=[int(k) for k in np.argsort(-power) if power[k]>=minimum]
    if not used or len(used)>size:
        raise ValueError('Unsupported active terms')
    spread=1.-dirs[:,:3]@dirs[:,:3].T
    # Include angular width in the distance between two sources.
    spread+=.032*np.abs(np.log(dirs[:,None,3]/dirs[None,:,3]))
    while len(used)<size:
        gap=spread[:,used].min(1)
        gap[used]=-1.
        used.append(int(np.argmax(gap)))
    return used


def compose(values,coeff):
    if (values.ndim!=3 or values.shape[1]!=3 or coeff.shape!=(values.shape[-1],3)
        or coeff.min()<0. or not np.isfinite(coeff).all() or not np.isfinite(values).all()):
        raise ValueError('Physical incidence and the same path response in each channel required')
    return np.einsum('nck,kc->nc',values,coeff)


def diff(pred,actual):
    if (pred.shape!=actual.shape or pred.ndim!=2 or pred.shape[1]!=3
            or not np.isfinite([pred,actual]).all() or np.mean(abs(actual))<=0):
        raise ValueError('Unexpected HDR scale')
    mae=np.abs(pred-actual)
    return dict(relative=float(mae.mean()/np.mean(abs(actual))),
          mae=float(mae.mean()),p95=float(np.percentile(mae/np.maximum(OPT['minimum_sensor'],actual),95.)))


def setup():
    original=read(sky.PAGE/'analytic.json')
    target=ROOT/original['source']
    if digest(target)!=original['sha']:
        raise ValueError('No calibrated irradiance')
    radiance=read(target)
    parent,screen,proof=il.design()
    vectors=np.array(radiance['directions'])
    weights=np.array(radiance['profiles'][OPT['source']]['fit']['energy'])
    active=choose(vectors,weights,OPT['count'],OPT['minimum_weight'])
    source=read(OUT/'edit.json')
    if digest(OUT/source['file'])!=source['sha'] or source['version']!=OPT['subject']:
        raise ValueError('Unregistered portrait')
    photo=read(CP/'03_relief/fit.json')['cameras'][0]
    header=lambda name:digest(ROOT/'scripts'/(name+'.py'))
    config=dict(source=source['sha'],original=original['sha'],calibration=digest(il.INDEX/'calibration.json'),
        size=[photo['width'],photo['height']],response=source['camera_response']['effective'],
        cells=active,directions=vectors[active].tolist(),fit=weights[active].tolist(),settings=OPT,
        sensor=digest(parent/'points.npz'),worker=header('probe_radiance_scan'),
        prepare=header('probe_ambient_portrait'),room=header('probe_incident_light'),check=header('probe_incident_turn'),
        basis=header('sky_fit'))
    root=WORK/signature(None,config,[])[:14]
    plan=root/'basis.json'
    if not plan.is_file():
        write(plan,config)
    if read(plan)!=config:
        raise ValueError('Changed transport design')
    return parent,root,config


def lamp(path,dirs,weights,shape):
    nominal=sky.render(np.asarray(dirs),weights,shape)
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        pending=path.with_name('incoming.exr')
        if not cv.imwrite(str(pending),np.ascontiguousarray(nominal[:,:,::-1])):
            raise ValueError('Could not write radiance')
        pending.replace(path)
    if not np.array_equal(cv.imread(str(path),-1)[:,:,::-1],nominal):
        raise ValueError('Unregistered radiance')
    return dict(file=str(path.resolve()),sha256=digest(path),gain=1.,tint=[1.]*3,
        rotation=np.eye(3).tolist(),yaw=0.,angles=[0.]*3)


def capture(root,config,key,coeff,stage):
    from .runtime import blender
    from .production_batches import on
    folder=root/key
    env=folder/'source.exr'
    result=folder/'meter.json'
    hdr=lamp(env,config['directions'],coeff,OPT['resolution'])
    plan=dict(input=digest(root/'basis.json'),light=hdr,weights=coeff.tolist(),settings=OPT[stage],
              name=key,size=config['size'])
    doc=folder/'request.json'
    if not doc.is_file():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Different light field')
    if not result.is_file():
        with on('CPU'):
            blender('Sensor '+key,'probe_radiance_scan',doc,file=OUT/'digital_human.blend',log=folder/'meter.log')
    info=read(result)
    raw=folder/'transport.exr'
    if (not info['reopened'] or info['source']!=digest(doc) or info['model']!=digest(folder/'portrait.blend')
        or info['image']!=digest(folder/'check.png') or info['raw']!=digest(raw)
        or info['device']!='CPU' or info['samples']!=OPT[stage]['spp'] or info['seed']!=OPT[stage]['seed']):
        raise ValueError('Unregistered render')
    rgb=cv.imread(str(raw),cv.IMREAD_UNCHANGED)
    if (rgb is None or rgb.dtype!=np.float32 or rgb.shape!=(*info['state']['resolution'][::-1],3)
        or not np.isfinite(rgb).all() or np.min(rgb)<-1.e-5):
        raise ValueError('Invalid HDR plate')
    return rgb[:,:,::-1].copy(),dict(file=folder.relative_to(ROOT),control=digest(result),
                peak=float(rgb.max()),mean=float(rgb.mean()))


def sample(rgb,uv,size):
    h,w=rgb.shape[:2]
    blur=cv.GaussianBlur(rgb,(0,0),2.8*h/size[1])
    coords=((uv+.5)*np.array([w,h])/size-.5).astype('f')
    return cv.remap(blur,coords[None,:,:],None,cv.INTER_LINEAR)[0]


def survey():
    cv.setNumThreads(2)
    parent,lab,header=setup()
    with np.load(parent/'points.npz') as obs:
        target=obs['reference']
        uv,fit=obs['pixels'],obs['fit']
    basis=np.array(header['fit'])
    capture_info={}
    def response(name,weight,stage):
        rgb,capture_info[name]=capture(lab,header,name,weight,stage)
        points=sample(rgb,uv,header['size'])
        rec=dict(sensor=digest(parent/'points.npz'),reference=diff(points,target),
             observed=capture_info[name],mixture=stage=='validation')
        write(lab/name/'response.json',rec)
        return points
    confirm=response('Mixed',basis,'validation')
    plates=[]
    for j,cell in enumerate(header['cells']):
        weight=np.zeros_like(basis)
        weight[j]=OPT['base_intensity']
        values=response(f'Sector_{cell:03d}',weight,'probe')
        plates.append(values/weight[j])
        if (j+1)%8==0:
            print('Measured',j+1,'of',len(basis),flush=True)
    mapping=np.stack(plates,axis=-1)
    estimated=compose(mapping,basis)
    metrics=diff(estimated,confirm)
    result=lab/'samples.npz'
    np.savez_compressed(result,transport=mapping,control=confirm,prediction=estimated)
    report=dict(root=lab.relative_to(ROOT),input=digest(lab/'basis.json'),basis=digest(result),
           error=metrics,measurements=capture_info,training=int(fit.sum()),reserve=int((~fit).sum()),
           valid=bool(metrics['relative']<=OPT['limit_relative'] and metrics['p95']<=OPT['limit_p95']))
    write(lab/'summary.json',report)
    write(PAGE/'summary.json',report)
    print('Predicted vs actual with full optics',metrics,report['valid'],flush=True)
    return report


if __name__=='__main__':
    survey()
