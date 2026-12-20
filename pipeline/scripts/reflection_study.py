"""Choose an oblique HDR placement by ray tracing both corneas and both lens surfaces."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
from .common import ROOT,MODELS,CP,read,write,digest
from . import studio_turn as turn
from .diffuser import WORK,REPORTS,OPT

CFG=read(ROOT/'configs/reflection-study.json')


def glint(energy,opt=CFG['iris']):
    if energy.ndim!=2 or energy.shape[1]<40 or not np.isfinite(energy).all():
        raise ValueError('Insufficient return samples')
    n=max(1,int(energy.shape[1]*.019))
    peak=np.partition(energy,-n,axis=1)[:,-n:].mean(axis=1)
    coverage=np.mean(energy>=opt['illuminated'],axis=1)
    return (.27*np.abs(coverage-opt['fraction'])/opt['fraction']+
            np.maximum(0.,opt['blackout']-coverage)*34.+
            np.maximum(0.,coverage-opt['plateau'])*5.+
            np.maximum(0.,opt['peak']-peak)*.074+
            np.maximum(0.,peak-opt['clip'])*.045)


def glass(energy,opt=CFG['glass']):
    if energy.ndim!=2 or not np.isfinite(energy).all():
        raise ValueError('Invalid lens contribution')
    return .35*energy.mean(1)+.47*np.maximum(0.,energy-opt['white']).mean(1)+.18*np.sqrt((energy**2).mean(1))


def subsets(data):
    if (data.ndim!=2 or data.shape[1]!=10 or not np.isfinite(data).all()
           or not np.allclose(np.linalg.norm(data[:,-3:],axis=1),1.,atol=1e-5)):
        raise ValueError('Invalid light direction')
    rng=np.random.default_rng(CFG['seed'])
    result={}
    for j in range(2):
        for layer in range(3):
            rows=data[(data[:,0]==j)&(data[:,1]==layer)]
            if layer==2:
                rows=rows[np.linalg.norm(rows[:,2:4],axis=1)<.95]
            if len(rows)<120:
                raise ValueError('Not enough samples '+str((j,layer,len(rows))))
            chosen=rng.choice(len(rows),min(len(rows),CFG['max_rays']),replace=False)
            result[j,layer]=rows[chosen,-3:].astype('d')
    return result


def trace():
    from .runtime import blender
    from .journal import signature
    from .diffusion_rig import SOURCE
    sky=read(CP/'feedback/p234_canthus/params.json')['optical_scene']['hdri']
    code=['probe_room_paths','probe_turn','studio_paths','probe_glass','trace_reflection','studio_reflex']
    plan=dict(config=CFG,sky=sky,source=digest(SOURCE),
              geometry=digest(CP/'06_features/fit.json'),workers={k:digest(ROOT/'scripts'/(k+'.py')) for k in code})
    folder=WORK/'direction'/signature(None,plan,[])[:16]
    doc=folder/'tracing.json'
    if not doc.is_file():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Different ray-tracing settings')
    if not (folder/'geometry.json').exists():
        blender('Oblique optical path','probe_room_paths',folder,file=SOURCE,log=folder/'geometry.log')
    rows=read(folder/'geometry.json')
    if digest(doc)!=rows['inputs'] or digest(folder/'rays.npy')!=rows['paths']:
        raise ValueError('Changed paths')
    return folder


def estimate(folder):
    import cv2 as cv
    cv.setNumThreads(2)
    sky=read(folder/'tracing.json')['sky']
    image=MODELS/'lighting'/sky['filename']
    if digest(image)!=sky['sha']:
        raise ValueError('Replaced HDR')
    hdr=cv.imread(str(image),cv.IMREAD_COLOR|cv.IMREAD_ANYDEPTH)
    gain=np.float32(sky['illuminant'])[::-1]*np.float32([.0722,.7152,.2126])
    lum=np.minimum(hdr,sky['limit'])@gain*sky['strength']
    room=cv.GaussianBlur(lum,(0,0),CFG['angular_filter'])
    raw=np.load(folder/'rays.npy',allow_pickle=False)
    groups=subsets(raw)
    def sweep(pitch,yaw):
        losses={}
        for (side,layer),directions in groups.items():
            source=turn.radiance(room,directions,pitch,yaw)
            metric=glint if layer==2 else glass
            losses[side,layer]=metric(source)
        weighted=np.stack([losses[k,0]*.55+losses[k,1]*.45 for k in range(2)])
        cornea=np.stack([losses[k,2] for k in range(2)])
        lens=.41*weighted.mean(axis=0)+.59*weighted.max(axis=0)
        eye=.64*cornea.mean(axis=0)+.36*cornea.max(axis=0)
        return [dict(rotation=[float(pitch),0.,float(y)],loss=float(lens[i]*1.47+eye[i]),
                     lens=float(lens[i]),iris=float(eye[i])) for i,y in enumerate(yaw)]
    meta=read(folder/'geometry.json')
    pitch,_,yaw=meta['angles']
    base=sweep(pitch,[yaw])[0]
    rows=[]
    for angle in np.radians(CFG['views']):
        rows+=sweep(angle,np.linspace(-np.pi,np.pi,CFG['yaws'],endpoint=False))
    candidates=turn.suppress(rows,CFG['candidates'],CFG['separation'])
    proof=folder/'orientations.json'
    record=dict(input=digest(folder/'geometry.json'),baseline=base,retained=candidates,
       bins=[dict(side=int(k),surface=int(layer),count=len(v)) for (k,layer),v in groups.items()],
       settings=CFG,assessments=rows)
    if not proof.exists():
        write(proof,record)
    if read(proof)!=record:
        raise ValueError('Non-reproducible scores')
    choice=dict(path=folder.relative_to(ROOT),sha256=digest(proof),active=base,
           subset=candidates,samples=len(raw))
    write(REPORTS/'directions.json',choice)
    print('Traced',len(raw),'Baseline',base,flush=True)
    for c in candidates:
        print('Retained',np.round(np.degrees(c['rotation']),2),'Reprojection costs',
                 round(c['lens'],4),round(c['iris'],4),round(c['loss'],4),flush=True)


if __name__=='__main__':
    estimate(trace())
