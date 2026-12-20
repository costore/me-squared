"""Quantify bright streaks inside both projected apertures by physical light group."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import cv2 as cv
import numpy as np
from .common import CP,OUT,ROOT,read,write,digest
OPT=read(ROOT/'configs/off-axis.json')
WORK=CP/'feedback'


def project(scene,rims,opt=OPT):
    w,h=scene['resolution']
    v=np.asarray(rims)*.001
    if v.ndim!=3 or v.shape[0]!=2 or v.shape[-1]!=3:
        raise ValueError('Expected two physical frame rims')
    cam=(v-scene['position_m'])@np.asarray(scene['camera_matrix'])[:3,:3]
    if not np.isfinite(cam).all() or np.any(cam[:,:,2]>=-.002):
        raise ValueError('The spectacle rim must lie in front of the camera')
    xy=cam[:,:,:2]*[1.,-1.]*(h*scene['lens_mm']/36.)/-cam[:,:,2:]+[.5*w-.5,.5*h-.5]
    masks=[]
    for points in xy:
        canvas=np.zeros((h,w),'u1')
        cv.fillPoly(canvas,[np.rint(points).astype('i')],1)
        pad=max(1,round(np.min(np.ptp(points,0))*opt['edge']))
        masks.append(cv.erode(canvas,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*pad+1,2*pad+1)))!=0)
    return np.stack(masks)


def glare(images,mask,opt=OPT):
    """Robust local contrast of a coherent high return in scene-linear luminance units."""
    full=images['Combined']
    group={k:v for k,v in images.items() if k!='Combined'}
    if not group or mask.sum()<100 or any(not np.isfinite(a).all() or a.shape!=mask.shape for a in images.values()):
        raise ValueError('Incomplete diagonal lens measurement')
    left,top,w,h=cv.boundingRect(mask.astype('u1'))
    recon=np.mean(np.abs((full-sum(group.values()))[mask]))/max(.003,np.mean(full[mask]))
    if recon>opt['recombine_tolerance']:
        raise ValueError('Radiometric groups do not add to the combined exposure')
    sigma=max(3.,opt['surround']*max(h,w))
    def residual(a):
        return cv.GaussianBlur(a,(0,0),1.45)-cv.GaussianBlur(a,(0,0),sigma)
    value=residual(full)
    limit=np.quantile(value[mask],opt['contrast_quantile'])
    bright=mask&(value>=max(opt['threshold'],limit))
    resp={k:np.maximum(0.,residual(v)[bright]).sum() for k,v in group.items()}
    total=max(1.e-7,sum(resp.values()))
    portion={k:float(x/total) for k,x in resp.items()}
    return dict(reconstruction=recon,contrast=limit,area=int(bright.sum()),pixels=int(mask.sum()),
               dominant=max(portion,key=portion.get) if bright.any() else None,attribution=portion)


def proof(src,lab,view,angles=None,opt=OPT):
    from .runtime import blender
    source=OUT/'reviews'/src.name/'digital_human.blend'
    return measure(source,src.name,lab,angles or opt['targets'],opt)


def measure(source,version,lab,angles,opt=OPT):
    from .runtime import blender
    result={}
    for angle in angles:
        dst=lab/angle
        info=dst/'request.json'
        goal=dict(scene=digest(source),version=version,view=angle,settings=opt)
        if info.exists() and read(info)!=goal:
            raise ValueError('Changed optical inspection')
        write(info,goal)
        if not (dst/'groups.json').exists():
            blender('Studio reflections '+angle,'probe_off_axis',dst,file=source,log=dst/'cycles.log')
        spec=read(dst/'spec.json')
        doc=read(dst/'groups.json')
        if doc['spec']!=digest(dst/'spec.json') or spec['source']!=goal['scene']:
            raise ValueError('Changed measured exposure')
        with np.load(WORK/version/'optics.npz') as data:
            rims=data['rims'][:,:,[0,2,1]]*[1.,-1.,1.]
        masks=project(spec['camera'],rims,opt)
        x,y,r,b=spec['box']
        channels={}
        for key,sha in doc['channels'].items():
            file=dst/(key+'.exr')
            if digest(file)!=sha:
                raise ValueError('Changed group '+key)
            values=cv.imread(str(file),cv.IMREAD_UNCHANGED)[:,:,:3]@np.float32([.0722,.7152,.2126])
            if values.shape==masks.shape[1:]:
                values=values[y:b,x:r]
            if values.shape!=(b-y,r-x):
                raise ValueError('Unknown aperture crop '+str(values.shape)+' '+str((b-y,r-x)))
            channels[key]=values
        reports=[glare(channels,mask[y:b,x:r],opt) for mask in masks]
        result[angle]=dict(summary=reports,sources=spec['sources'],images=doc,version=version)
        write(dst/'analysis.json',result[angle])
        print('Off axis',angle,[str([q['dominant'],q['contrast'],q['reconstruction']]) for q in reports],flush=True)
    write(lab/'result.json',result)
    return result
