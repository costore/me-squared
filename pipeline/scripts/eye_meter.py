"""Measure reflected and transmitted studio light paths with independent Cycles groups."""
from copy import deepcopy
import numpy as np
from .common import ROOT,CP,digest,read,write

OPT=read(ROOT/'configs/eye-meter.json')
LABELS=('Softbox','Bounce','Strip','Kicker')


def settings(anchor,shot,sha,opt=OPT):
    if (shot not in ('eye','matched','front','bare_front') or shot not in opt['shots'] or
            set(anchor['lights'])!=set(LABELS) or anchor.get('bank') or not anchor.get('eyelight')
            or not anchor.get('companion') or anchor['exposure']!=0.):
        raise ValueError('Expected a measured four-light rig and two eye panels')
    edge,samples=opt['shots'][shot]
    low=[deepcopy(anchor['companion'])]+[dict(location=p,size=w,color=opt['panel_color'],power=gain)
          for p,w,gain in opt['diffusers']]
    groups={name:name for name in LABELS}
    groups.update(Upper='Eye • reflected strip',Ambient='WORLD',Fixed=None)
    groups.update({f'Lower{i:02d}':f'Fill test {i:02d}' for i in range(len(low))})
    cfg=dict(samples=samples,percent=100,seed=opt['seed'],sum_tolerance=opt['sum_tolerance'],
             grid=opt['grid'],looks=opt['looks'])
    return dict(anchor=deepcopy(anchor),source=sha,edge=edge,shot=shot,settings=cfg,
          panels=low,sources=groups,gain=opt['probe_gain'])


def develop(spec,values,low,look,name):
    values=np.asarray(values,float)
    if (values.shape!=(7,) or not np.isfinite(values).all() or min(values)<=0 or not 0<=low<len(spec['panels'])
            or not 0<=look<len(spec['settings']['looks'])):
        raise ValueError('Invalid light panel or flux')
    profile=deepcopy(spec['anchor'])
    profile['name']=name
    profile['look']=spec['settings']['looks'][look]
    for k,v in zip(LABELS,values[:4],strict=True):
        profile['lights'][k][2]*=float(v)
    profile['eyelight']['power']*=float(values[4])
    profile['companion']=deepcopy(spec['panels'][low])
    profile['companion']['power']*=float(values[5])
    profile['environment']*=float(values[6])
    return profile


def capture(source,lab,anchor,render=False,opt=OPT):
    from .runtime import blender
    from .portrait_meter import inspect
    sha=digest(source)
    inputs={}
    for shot in opt['shots']:
        directory=lab/shot
        spec=settings(anchor,shot,sha,opt)
        doc=directory/'spec.json'
        if render and not doc.is_file():
            write(doc,spec)
        if read(doc)!=spec:
            raise ValueError('Changed lighting experiment '+shot)
        if render and not (directory/'groups.json').is_file():
            blender('Transmitted fill '+shot,'probe_eye_meter',directory,file=source,log=directory/'meter.log')
        result=inspect(directory,spec)
        meta=read(directory/'camera.json')
        groups=read(directory/'groups.json')
        expected='Camera • reference' if shot=='matched' else 'Portrait • '+shot.removeprefix('bare_')
        if (meta['camera_matrix']!=groups['matrix'] or meta['lens_mm']!=groups['lens'] or
             max(meta['resolution'])!=spec['edge'] or meta['eye']!=expected or meta['bare']!=(shot in ('bare_front','eye'))):
            raise ValueError('Wrong light meter viewpoint')
        inputs[shot]={k:digest(directory/(k+'.json')) for k in ['groups','camera','display']}
        print(shot,'light accounting',float(result['relative_mae']),flush=True)
    return inputs


def pilot(lab=None,base=CP/'16_portraits',opt=OPT):
    from .assembly import EDIT
    lab=lab or CP/'rehearsal/eye-meter'/opt['anchor']
    rows=read(base/'scalp-light/solutions.json')['profiles']
    anchor=next(r for r in rows if r['name']==opt['anchor'])
    return capture(base/'source'/EDIT,lab,anchor,True,opt)


def intensities(spec,designs):
    matrix=[]
    for values,index in designs:
        develop(spec,values,index,0,'numeric')
        terms=dict(zip(LABELS,values[:4],strict=True),Upper=values[4],Ambient=values[6],Fixed=1.)
        terms[f'Lower{index:02d}']=values[5]/spec['gain']
        matrix.append([terms.get(label,0.) for label in spec['sources']])
    return np.asarray(matrix,float)


def design(index,n,seed,opt=OPT):
    from scipy.stats import qmc
    bounds=np.array(opt['bounds']).T
    engine=qmc.Sobol(d=7,seed=seed+index,scramble=True)
    values=engine.random_base2(int(np.ceil(np.log2(n))))[:n]
    # A measured reference point and a locally concentrated subset, as well as wide exploration.
    out=qmc.scale(values,*bounds)
    out[::3]=1.+(out[::3]-1.)*.44
    out[0]=1.
    return out


def transport(folder,sigma):
    import cv2 as cv
    from .incident_layers import pixels
    spec=read(folder/'spec.json')
    size=read(folder/'camera.json')['resolution']
    result=np.empty((size[1],size[0],3,len(spec['sources'])),'f')
    for i,k in enumerate(spec['sources']):
        x=pixels(folder/(k+'.exr'))
        if x.shape!=result.shape[:3] or not np.isfinite(x).all():
            raise ValueError('Invalid calibration at '+k)
        result[:,:,:,i]=cv.GaussianBlur(x,(0,0),sigma) if sigma else x
    return result


def _readout(paths,weights,cube,color):
    # Same trilinear interpolation as portrait_meter.display, in one pass per sample.
    n=len(cube)
    grid=6.4*np.linspace(0.,1.,n)**3
    gray=np.empty((len(weights),len(paths),3 if color else 1),np.float32)
    index=np.empty(3,np.int64)
    t=np.empty(3,np.float64)
    luma=np.array([.27,.64,.09])
    for i in range(len(weights)):
        for j in range(len(paths)):
            for c in range(3):
                x=0.
                for k in range(weights.shape[1]):
                    x+=paths[j,c,k]*weights[i,k]
                r=max(0,min(n-2,np.searchsorted(grid,x)-1))
                index[c]=r
                t[c]=min(1.,max(0.,(x-grid[r])/(grid[r+1]-grid[r])))
            for channel in range(gray.shape[2]):
                gray[i,j,channel]=0.
            for a in range(2):
                for b in range(2):
                    for c in range(2):
                        gain=(t[0] if a else 1.-t[0])*(t[1] if b else 1.-t[1])*(t[2] if c else 1.-t[2])
                        for u in range(3):
                            v=gain*cube[index[0]+a,index[1]+b,index[2]+c,u]
                            if color:
                                gray[i,j,u]+=v
                            else:
                                gray[i,j,0]+=v*luma[u]
    return gray


_mapped=None


def readout(fields,weights,cube,color=False):
    from numba import njit
    global _mapped
    if (fields.ndim!=3 or fields.shape[1]!=3 or weights.ndim!=2 or fields.shape[-1]!=weights.shape[-1] or
            cube.shape!=(len(cube),)*3+(3,) or len(cube)<2):
        raise ValueError('Incompatible light groups or display transform')
    if _mapped is None:
        _mapped=njit(cache=True,fastmath=True)(_readout)
    out=_mapped(np.ascontiguousarray(fields,np.float32),np.ascontiguousarray(weights,np.float64),
                   np.ascontiguousarray(cube,np.float64),color)
    return out if color else out[:,:,0]


def detail_cost(eye):
    if eye.ndim!=2 or eye.shape[1]<20:
        raise ValueError('Insufficient aperture samples')
    middle,peak=np.percentile(eye,[50.,99.45],axis=1)
    black=(eye<.015).mean(1)
    active=(eye>middle[:,None]+.085).mean(1)
    pos=lambda value:np.maximum(value,0.)
    return (.21*pos(black-.111)+.51*pos(.047-middle)+.36*pos(middle-.077)+
            .093*pos(.50-peak)+.12*pos(peak-.82)+.48*pos(active-.085)+.36*pos(.011-active))


def tone_cost(area,ref):
    if area.shape[1:]!=ref.shape or area.ndim!=2:
        raise ValueError('Samples and target must refer to the same area')
    lo,mid,hi=np.percentile(area,[10.,50.,90.],axis=1)
    a,b,c=np.percentile(ref,[10.,50.,90.])
    common=np.abs(area-ref).mean(1)
    return (.29*common+.17*np.abs(lo-a)+.14*np.abs(mid-b)+.11*np.abs(hi-c)+
            .22*np.abs((hi-lo)-(c-a))+.07*np.abs((area>.982).mean(1)-(ref>.982).mean()))


def gather(lab,view,opt=OPT):
    import cv2 as cv
    from .evaluate import sample_regions
    from .glare import area_from_pose
    from .studio_hair import region,SET
    rng=np.random.default_rng(opt['seed'])
    root=lab/'matched'
    masks=sample_regions(view)
    masks['hair']=region(view,SET['guard'])[0]
    rgb=transport(root,opt['sigma']['matched'])
    size=rgb.shape[1::-1]
    source=(cv.resize(view['rgb'],size,interpolation=cv.INTER_AREA).astype('f')@
              np.array([.27,.64,.09],'f'))/255.
    blocks,regions,offset=[],{},0
    for k,w in opt['region_weights'].items():
        valid=cv.resize(masks[k].astype('f'),size,interpolation=cv.INTER_AREA)>.96
        y,x=np.where(valid)
        if len(y)<16:
            continue
        keep=min(len(y),int(opt['subsamples'])*(3 if k in ('skin','hair') else 1))
        pick=rng.choice(len(y),keep,replace=False)
        i,j=y[pick],x[pick]
        blocks.append(rgb[i,j])
        regions[k]=slice(offset,offset+keep),source[i,j],w
        offset+=keep
    eye=lab/'eye'
    camera=read(eye/'camera.json')
    mask=area_from_pose(camera)
    rows=transport(eye,opt['sigma']['eye'])[mask]
    blocks.append(rows)
    return dict(groups=np.concatenate(blocks),regions=regions,iris=slice(offset,offset+len(rows)))


def estimate(spec,buf,lut,trials):
    if not buf['regions'] or 'eyes' not in buf['regions']:
        raise ValueError('Missing registered aperture')
    weights=intensities(spec,trials)
    batch=readout(buf['groups'],weights,lut)
    score=detail_cost(batch[:,buf['iris']])
    for part,ref,w in buf['regions'].values():
        score+=w*tone_cost(batch[:,part],ref)
    score+=.012*np.mean(np.log(np.asarray([v for v,_ in trials]))**2,axis=1)
    if not np.isfinite(score).all():
        raise ValueError('Nonfinite predicted exposure')
    return score


def shortlist(lab,view,opt=OPT):
    from .portrait_meter import responses
    buf=gather(lab,view,opt)
    spec=read(lab/'eye/spec.json')
    luts=responses(lab/'eye')
    prelim=[]
    for i in range(len(spec['panels'])):
        test=[(v,i) for v in design(i,opt['rough_grid'],opt['seed'],opt)]
        for k,table in enumerate(luts):
            scores=estimate(spec,buf,table,test)
            for j in np.argsort(scores)[:opt['per_look']]:
                prelim.append(dict(look=k,panel=i,weights=test[j][0].tolist(),estimate=float(scores[j])))
            print('Matrix',i,k,'ref',round(float(scores[0]),5),'best',round(float(np.min(scores)),5),flush=True)
    return sorted(prelim,key=lambda r:r['estimate'])[:opt['refine']]


def forecast(groups,weights,lut):
    return readout(groups.reshape(-1,*groups.shape[-2:]),weights[None,:],lut,True)[0].reshape(*groups.shape[:-1])


def promote(rows,anchor,limit,opt=OPT):
    safe=[r for r in rows if r['aperture']['near_black']<=opt['max_dark']
            and r['total']<=anchor['total']+opt['predicted_excess']
            and r['alignment']>=anchor['alignment']-opt['alignment_guard']]
    unique=set()
    keep=[]
    for row in sorted(safe,key=lambda r:r['total']):
        key=(row['panel'],row['look'])
        if key not in unique:
            unique.add(key)
            keep.append(row)
    return keep[:limit]


def face_control(view,shape,opt):
    """Use identical landmark transforms on both inputs. No descriptors leave memory."""
    import cv2 as cv
    from .common import MODELS
    recognizer=cv.FaceRecognizerSF.create(str(MODELS/'face_recognition_sface_2021dec.onnx'),'')
    h,w=shape
    size=(w,h)
    boxes=[]
    coord=view['pts'][:,:2]*np.array(size)/view['rgb'].shape[1::-1]
    for shift in opt['offsets']:
        xy=coord+shift
        boxes.append(np.r_[xy.min(0),np.ptp(xy,axis=0),xy[[468,473,1,61,291]].ravel()].astype('f'))
    def score(im):
        bgr=cv.cvtColor(im,cv.COLOR_RGB2BGR)
        feats=np.stack([recognizer.feature(recognizer.alignCrop(bgr,box)).ravel().astype(float) for box in boxes])
        return feats/np.maximum(1.e-8,np.linalg.norm(feats,axis=1,keepdims=True))
    target=score(cv.resize(view['rgb'],size,interpolation=cv.INTER_AREA))
    def predict(sample):
        observed=score(np.clip(sample*255.+.5,0,255.).astype('u1'))
        return float(np.median(np.sum(observed*target,axis=1)))
    return predict


def glare_control(lab,opt):
    import cv2 as cv
    from .studio_quality import apertures,aligned,proof
    front=read(lab/'front/camera.json')
    bare=read(lab/'bare_front/camera.json')
    aligned(front,bare)
    with np.load(CP/'feedback'/front['version']/'optics.npz') as geometry:
        masks=apertures(front,geometry['rims'])
    x,y,w,h=cv.boundingRect(np.any(masks,axis=0).astype('u1'))
    cut=(slice(max(0,y-14),y+h+14),slice(max(0,x-14),x+w+14))
    use=masks[(slice(None),*cut)]
    full=transport(lab/'front',opt['sigma']['front'])[cut].copy()
    clear=transport(lab/'bare_front',opt['sigma']['bare_front'])[cut].copy()
    def predict(weights,cube):
        return float(proof(forecast(full,weights,cube),forecast(clear,weights,cube),use)['cost'])
    return predict


def refine(lab,view,test,opt=OPT):
    import cv2 as cv
    from .glare import area_from_pose,details
    from .portrait_meter import responses
    from .studio_quality import visibility
    cv.setNumThreads(1)
    spec=read(lab/'eye/spec.json')
    reference=dict(look=spec['settings']['looks'].index(spec['anchor']['look']),panel=0,
                      weights=[1.]*7)
    assert spec['shot']=='eye'
    lut=responses(lab/'eye')
    buf=gather(lab,view,opt)
    reference['estimate']=float(estimate(spec,buf,lut[reference['look']],[(reference['weights'],0)])[0])
    coefficients=opt['rank_weights']
    camera=read(lab/'eye/camera.json')
    iris=area_from_pose(camera)
    x,y,w,h=cv.boundingRect(iris.astype('u1'))
    crop=np.s_[y:y+h,x:x+w]
    micro=transport(lab/'eye',opt['sigma']['eye'])[crop].copy()
    subject=transport(lab/'matched',opt['sigma']['matched'])
    alignment=face_control(view,subject.shape[:2],opt)
    glare=glare_control(lab,opt)
    results=[]
    for n,row in enumerate([reference,*test]):
        weights=intensities(spec,[(row['weights'],row['panel'])])[0]
        look=lut[row['look']]
        detail=details(forecast(micro,weights,look),iris[crop])
        light=float(detail['cost']+visibility(detail))
        penalty=glare(weights,look)
        identity=alignment(forecast(subject,weights,look))
        total=(coefficients['aligned']*(1.-identity)+coefficients['registered']*row['estimate']+
              coefficients['detail']*light+coefficients['glare']*penalty)
        if not np.isfinite(total):
            raise ValueError('Invalid numerical ranking')
        results.append(dict(row,total=float(total),alignment=identity,aperture=detail,lens=penalty))
        if n%10==0:
            print('Predictions',n,len(test),round(total,5),flush=True)
    return results[0],results[1:]


def provenance(spec,inputs,anchor,rows,opt=OPT):
    if not isinstance(anchor,dict) or not isinstance(rows,list) or not rows:
        raise ValueError('Empty metering search')
    selected=promote(rows,anchor,opt['finalists'],opt)
    profiles=[develop(spec,row['weights'],row['panel'],row['look'],f'bounce_{i+1:02d}')
              for i,row in enumerate(selected)]
    return dict(inputs=inputs,settings=opt,base=anchor,trials=rows,selected=selected,profiles=profiles,
          method='Numerical forecasts from calibrated radiance groups. Not rendered results.')


def check_plan(record,spec,inputs,opt=OPT):
    expected=provenance(spec,inputs,record['base'],record['trials'],opt)
    if expected!=record:
        raise ValueError('Inconsistent numerical candidates')


def proposals(source,lab,anchor,render=False,opt=OPT):
    inputs=capture(source,lab,anchor,render,opt)
    path=lab/'plan.json'
    spec=read(lab/'eye/spec.json')
    if render and not path.is_file():
        from .analyze_photos import selected
        view=selected()[0]
        coarse=shortlist(lab,view,opt)
        baseline,final=refine(lab,view,coarse,opt)
        write(path,provenance(spec,inputs,baseline,final,opt))
    record=read(path)
    check_plan(record,spec,inputs,opt)
    return record['profiles']


def audition(base=CP/'16_portraits',opt=OPT,limit=4):
    from .assembly import EDIT
    from .delivery import LIGHTING
    from .portraits import one,values,sample_regions,selected
    lab=CP/'rehearsal/eye-meter'/opt['anchor']
    rows=read(base/'scalp-light/solutions.json')['profiles']
    anchor=next(r for r in rows if r['name']==opt['anchor'])
    source=base/'source'/EDIT
    profiles=proposals(source,lab,anchor,True,opt)
    view=selected()[0]
    ref=values(view['rgb'].astype('f')/255.,sample_regions(view))
    scores=[]
    print('Proposals for full rendering',len(profiles),flush=True)
    for rig in profiles[:limit]:
        proposal=dict(design='Physical catchlight and lower panels, measured contribution to eye, skin and frontal reflection.',
              source=anchor['name'])
        record=one(source,lab/'proof',rig,view,ref,LIGHTING,proposal)
        scores.append(record)
        write(lab/'pilot.json',dict(scores=scores,reference=ref,source=digest(source),
                 best=min(scores,key=lambda r:r['result'])['name']))
    return scores
