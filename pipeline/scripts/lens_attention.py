"""Calibrate paired eye-crop landmarks from independent RGB views of the actual optical system."""
from pathlib import Path
import cv2 as cv
import numpy as np
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/lens-attention.json')


class Iris:
    def __init__(self,settings=OPT):
        import mediapipe
        from tflite_runtime.interpreter import Interpreter
        path=Path(mediapipe.__file__).resolve().parent/settings['model']
        if digest(path)!=settings['model_sha256']:
            raise ValueError('Unexpected standalone RGB iris landmark model')
        self.model=Interpreter(model_path=str(path),num_threads=1)
        self.model.allocate_tensors()
        self.input=self.model.get_input_details()[0]['index']
        self.output=next(o['index'] for o in self.model.get_output_details()
                   if o['name']=='output_iris' and np.prod(o['shape'])==15)

    def detect(self,rgb):
        if rgb.shape!=(64,64,3) or rgb.dtype!=np.uint8:
            raise ValueError('Expected an unnormalized RGB8 64 x 64 crop')
        self.model.set_tensor(self.input,np.ascontiguousarray(rgb[None],dtype='f')/255.)
        self.model.invoke()
        return self.model.get_tensor(self.output).reshape(5,3)[:,:2]


def crop(center,width,angle,side):
    """Map model coordinates directly to native photo coordinates."""
    c,s=np.cos(angle),np.sin(angle)
    linear=np.array([[c,-s],[s,c]])*width/64.
    if side=='R':
        linear[:,0]*=-1.
    return np.c_[linear,np.asarray(center)-linear@[32.,32.]]


def correspondences(affine,points):
    return points@affine[:,:2].T+affine[:,2]


def angles(size):
    v=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    return size*np.r_[[[0.,0.]],v,(v+v[:,::-1]*np.array([-1.,1.]))/np.sqrt(2.)]


def calibrate(directions,positions,limit_px):
    """Reserve diagonal eye rotations as a control for monocular foreshortening."""
    train=directions[:5]
    matrix=np.linalg.lstsq(train,positions[:5]-positions[0],rcond=None)[0]
    error=np.linalg.norm(directions@matrix+positions[0]-positions,axis=1)
    held=np.sqrt(np.mean(error[5:]**2))
    diagonal=np.diag(matrix)*[1.,-1.]
    condition=np.linalg.cond(matrix)
    valid=(held<=limit_px and np.min(diagonal)>22. and np.max(diagonal)<128.
           and condition<3.48 and error[:5].max()<=1.68*limit_px)
    return dict(matrix=matrix,residual_px=error,held_rms_px=held,supported=bool(valid),
                condition=float(min(condition,1.e12)))


def remedy(calibration,disparity,limit_deg,gain):
    if not calibration['supported']:
        return np.zeros(2)
    delta=np.linalg.solve(calibration['matrix'].T if isinstance(calibration['matrix'],np.ndarray)
                        else np.array(calibration['matrix']).T,disparity)*gain
    return delta*min(1.,np.deg2rad(limit_deg)/max(np.linalg.norm(delta),1.e-8))


def crops(landmarks,side,opt):
    a,b=np.asarray(landmarks)[[0,len(landmarks)//2]]
    delta=b-a
    length=np.linalg.norm(delta)
    center=(a+b)/2.
    offset=np.arctan2(delta[1],delta[0])
    return [crop(center+length*np.asarray(v),length*z,np.deg2rad(a)+offset,side)
             for z in opt['scales'] for a in opt['rolls_deg'] for v in opt['offsets']]


def detect(model,image,windows):
    # For repeatable subpixel sampling, prefilter only at the decimation scale
    # then apply the exact inverse affine transform to the five output points.
    width=np.linalg.norm(windows[0][:,0])
    smooth=cv.GaussianBlur(image,(0,0),max(.1,.344*width))
    labels=[]
    for a in windows:
        trans=a.copy()
        trans[:,2]+=.5*a[:,:2].sum(1)
        patch=cv.warpAffine(smooth,trans,(64,64),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,
                            borderMode=cv.BORDER_REPLICATE)
        labels.append(correspondences(a,model.detect(patch)))
    return np.stack(labels)


def recover_arc(luma,visible,hint):
    """Look for a coherent dark-to-light radial edge in the open palpebral aperture."""
    from .raster import sample
    from .regions import blur
    hint=np.asarray(hint,'d')
    r=hint[2]
    a=np.arange(144)*(2.*np.pi/144.)
    unit=np.stack([np.cos(a),np.sin(a)],1).astype('f')
    valid=cv.distanceTransform(visible.astype('uint8'),cv.DIST_L2,5)
    image=blur(luma.astype('f'),max(.61,.033*r))
    radial=np.stack([cv.Sobel(image,-1,i,1-i,ksize=3)*.125 for i in [1,0]],axis=2)
    def evaluate(X):
        pts=(X[:,None,:2]+unit[None]*X[:,None,2:]).astype('f')
        d=sample(valid,pts)
        weight=np.clip((d-1.)/(.127*r),0.,1.)
        geo=sample(radial,pts)
        slope=np.sum(geo*unit[None],axis=2)*r
        low=sample(image,pts-.113*r*unit)
        high=sample(image,pts+.113*r*unit)
        edge=np.tanh((high-low)*10.)*.54+np.tanh(slope*1.82)*.46
        coherence=np.sum(weight*edge,1)/np.maximum(1.,np.sum(weight,1))
        spread=np.sum(weight,1)
        score=np.sum(weight*edge,1)/np.maximum(1.,spread)**.61
        bias=((X-hint)/([.17*r,.53*r,.13*r]))**2
        prior=bias@[.058,.052,.19]
        return score-prior,coherence,spread
    best=hint
    for step,halves in [(r*.068,(4,10,3)),(r*.013,(6,7,5)),(r*.0038,(5,5,4))]:
        dx,dy,dr=[np.arange(-s,s+1) for s in halves]
        grid=best+step*np.stack(np.meshgrid(dx,dy,dr),-1).reshape(-1,3)
        scores,coherence,coverage=evaluate(grid)
        k=np.argmax(scores)
        best=grid[k]
    return best,dict(arc_sample_count=int(coverage[k]),coherence=coherence[k],score=scores[k])


def composite_control(base,probe,hints):
    """Only calibration crops reuse the fixed part of the parent rendering. Neither image is a photo."""
    out=base.copy()
    for x,y,r in hints:
        roi=np.s_[max(0,round(y-r*1.62)):round(y+r*1.62),max(0,round(x-3.42*r)):round(x+3.42*r)]
        out[roi]=probe[roi]
    return out


def fuse(measurements,config):
    """Prefer a well supported optical edge to apparent iris displacement caused by glare."""
    result=[]
    for data in measurements:
        a=data['tracker']
        b=data['edge']
        threshold=config['maximum_deg']
        p=remedy(a,np.asarray(data['tracker_px']),threshold,1.)
        q=remedy(b,np.asarray(data['edge_px']),threshold,1.)
        edge=np.clip((data['edge_confidence']-.21)/.36,0.,1.)*b['supported']
        va=np.full(2,.61*float(a['supported']))
        if edge>.6:
            va/=1.+((p-q)/[.038,.061])**2
        vb=edge*1.94
        v=(p*va+q*vb)/(va+vb+config['prior'])
        result.append(v*config['gain'])
    both=np.array(result)
    # Both eyes see the same scene. Limit vertical disparity, without changing
    # the socket positions, canthi, lid heights or the native iris diameters.
    if len(both)>1 and np.all(np.linalg.norm(both,axis=1)>.001):
        mid=both[:,1].mean()
        both[:,1]=mid+np.clip(.58*(both[:,1]-mid),-.0075,.0075)
    length=np.linalg.norm(both,axis=1)
    both*=np.minimum(1.,np.deg2rad(config['maximum_deg'])/np.maximum(1.e-8,length))[:,None]
    both[length<config['floor_px']/78.]=0.
    return both


def probe(parent,folder,view,cfg,opt):
    from .runtime import blender
    control=folder/'angles'
    control.mkdir(exist_ok=True,parents=True)
    params=control/'inputs.json'
    directions=angles(opt['excursion_rad'])
    pupils=[i['observed'] for i in read(CP/'06_features/fit.json')['eyes']]
    header=dict(sha256=digest(parent/'portrait.blend'),poses=directions.tolist(),
                registered=pupils,frame=list(view['rgb'].shape[1::-1]),samples=opt['probe_samples'],
                prior=cfg['optical_scene'].get('axis_shift_rad',{}))
    if params.exists() and read(params)!=header:
        raise RuntimeError('Gaze study inputs changed')
    write(params,header)
    completed=control/'complete.json'
    if not completed.exists() or not read(completed).get('material') or not all(
            (control/(prefix+'%02d.png'%i)).is_file() for i in range(len(directions)) for prefix in ('','id_')):
        blender('gaze-angles','probe_gaze',control,file=parent/'portrait.blend',log=folder/'gaze.log')
    status=read(completed)
    if status['source']!=digest(params) or len(status['png'])!=len(directions):
        raise RuntimeError('Incomplete gaze calibration')
    return control,pupils,directions


def errors(source,measured):
    def residual(k):
        return np.stack([np.asarray(u[k])[:2]-np.asarray(v[k])[:2] for u,v in zip(measured,source)])
    tracker=residual('tracker')
    edge=residual('edge')
    t=np.linalg.norm(tracker,axis=1)
    e=np.linalg.norm(edge,axis=1)
    return dict(tracker_px=t,edge_px=e,edge_vertical_error=edge[:,1],
                score=.295*t.mean()+.705*e.mean())


class Exposure:
    """Crop geometry stays fixed over all rotation probes and full matched renders."""

    def __init__(self,view,opt=OPT):
        from .regions import masks
        self.windows=[crops(view['ann']['eyelids'][i],side,opt) for i,side in enumerate('RL')]
        self.model=Iris(opt)
        self.mask=masks(view)['eyes']>.45
        self.pupils=[i['observed'] for i in read(CP/'06_features/fit.json')['eyes']]

    def __call__(self,rgb):
        from .transport import LUMA
        lum=(rgb.astype('f')/255.)@LUMA
        positions=[]
        for windows,iris,side in zip(self.windows,self.pupils,'RL'):
            pose=detect(self.model,rgb,windows)
            middle=np.median(pose,axis=0)
            scatter=np.median(abs(pose[:,0]-middle[0]),axis=0)
            edge,fit=recover_arc(lum,self.mask,iris)
            positions.append(dict(side=side,tracker=middle[0],edge=edge,fit=fit,
                                dispersion_px=scatter,extremes=middle[1:]))
        return positions


def rgb8(file,view):
    from .feedback import load_rgb
    y=load_rgb(file,view['rgb'].shape[1::-1])
    return np.rint(y*255.).astype('uint8')


def material_edges(rgb,hints):
    from .periocular import circle_from_edges
    r,g,b=np.moveaxis(rgb,-1,0)
    y,x=np.ogrid[:len(rgb),:rgb.shape[1]]
    active=(r+g+b)>.5
    out=[]
    for u,v,radius in hints:
        eye=active&(abs(x-u)<3.41*radius)&(abs(y-v)<1.82*radius)
        eye=cv.erode(eye.astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
        disk=eye&((g+b)>r)&(r<.5)
        pos,size,record=circle_from_edges(disk,eye,[u,v,radius])
        out.append(np.r_[pos,size])
    return np.stack(out)


def fused_observation(item,measured,origin,goal,hint):
    """Use physical ID response where the RGB detector does not give a linear angular response.
    Require agreement for the direction of a vertical correction. Horizontal disagreements
    revert to the registered center so that a reflected lamp cannot induce strabismus.
    """
    reference=np.asarray(hint)[:2]
    offset=np.asarray(goal)[:2]-reference
    delta=reference-np.asarray(origin)[:2]
    if not measured['supported'] or item['edge_confidence']<.57:
        return item
    pixel=item['tracker_px']
    diff=np.asarray(goal)[:2]-origin[:2]
    vertical=(diff[1]*pixel[1]>0. and diff[1]*item['edge_px'][1]>0.)
    strength=[.17 if diff[0]*pixel[0]<0. else .48,.766 if vertical else .078]
    return dict(**{k:v for k,v in item.items() if k not in ('edge','edge_px')},
            edge=measured,edge_px=delta+offset*strength,
            raw_edge=item['edge'],raw_disparity=item['edge_px'],vertical_supported=bool(vertical))


def measure(parent,folder,view,cfg,opt):
    control,pupils,directions=probe(parent,folder,view,cfg,opt)
    model=Exposure(view,opt)
    base=rgb8(parent/'matched.png',view)
    truth=model(view['rgb'])
    current=model(base)
    observations=[]
    centers=[]
    status=read(control/'complete.json')
    for i in range(len(directions)):
        file=control/('%02d.png'%i)
        if digest(file)!=status['png'][file.name]:
            raise ValueError('Incomplete calibration frame')
        probe_image=rgb8(file,view)
        rendered=composite_control(base,probe_image,pupils)
        observations.append(model(rendered))
        material=control/('id_%02d.png'%i)
        if digest(material)!=status['material'][material.name]:
            raise ValueError('Invalid registered control')
        centers.append(material_edges(rgb8(material,view).astype('f')/255.,pupils))
    measurements=[]
    for j in range(2):
        state={}
        for u in ['tracker','edge']:
            points=np.stack([row[j][u][:2] for row in observations])
            limit=opt['held_limit_px']*(1.57 if u=='edge' else 1.)
            state[u]=calibrate(directions,points,limit)
            state[u+'_px']=truth[j][u][:2]-current[j][u][:2]
        state['edge_confidence']=min(truth[j]['fit']['coherence'],current[j]['fit']['coherence'])
        slope=calibrate(directions,np.asarray(centers)[:,j,:2],opt['held_limit_px'])
        measurements.append(fused_observation(state,slope,centers[0][j],truth[j]['edge'],pupils[j]))
    offsets=fuse(measurements,opt)
    history=dict(truth=truth,rendered=current,score=errors(truth,current),calibration=observations,
                 directions=directions,material_ids=centers,measurements=measurements,adjustment=offsets,
                 independent_controls=[5,6,7,8],crops_per_eye=len(model.windows[0]),
                 disclaimer='Estimates of apparent iris placement under refraction, not an absolute gaze direction.')
    write(folder/'eye_calibration.json',history)
    return history


class RejectedMeasurement(ValueError):
    pass


def proposal(parent,folder,cfg,view):
    """Interrogate nine rotations with the standalone MediaPipe Iris model and limbal edges. Fuse the paired offsets only if diagonally held-out 3D rotations predict the observed displacement."""
    report=folder/'eye_calibration.json'
    if not report.exists():
        measure(parent,folder,view,cfg,OPT)
    fit=read(report)
    if np.max(abs(np.array(fit['adjustment'])))<.001:
        raise RejectedMeasurement('No resolvable direction survived controls')
    angles=cfg['optical_scene'].setdefault('axis_shift_rad',{})
    for key,increment in zip('RL',fit['adjustment']):
        angles[key]=np.asarray(angles.get(key,[0.,0.]))+increment
    cfg['quality']=OPT['samples']
    return dict(optics=angles,adjustment=fit['adjustment'],calibration=fit['measurements'],
                initial=fit['score'],prior='Retain both fitted eye orientations with no mirroring')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .periocular import extract
    view=selected()[0]
    previous=read(folder/'eye_calibration.json')
    new=Exposure(view)(rgb8(folder/'matched.png',view))
    proof=[r[0] for r in extract(folder,view)]
    score=errors(previous['truth'],new)
    photometry=consistency(parent,folder,before,after,['eyes','periocular'])
    old=previous['score']
    ok=score['score']<old['score']*.92 and max(score['edge_px'])<max(old['edge_px']) and all(
             p['arc']['rmse']<1.4 for p in proof)
    return ok and photometry['dino'][1]<photometry['dino'][0]*1.032,dict(centers=new,initial=old,
               observed=score,refracted=proof,features=photometry)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .analyze_photos import selected
    ann=selected()[0]['ann']
    reason='' if 'eyelids' in ann and len(ann['eyelids'])==2 else 'No calibrated pair of eyelid arcs'
    search(sys.modules[__name__],'joint','fixation','p86_fixation','eye bare_eye face left45 right45',
           reason,errors=(RejectedMeasurement,))
