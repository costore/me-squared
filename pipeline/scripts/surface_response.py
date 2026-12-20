"""Measure the current skin shader by rendering both sides of a material perturbation."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import time
import numpy as np
import cv2 as cv
from scipy.optimize import least_squares
from .common import CP,ROOT,digest,read,write
from .regions import smooth
from .runtime import blender

OPT=read(ROOT/'configs/response.json')


def schedule(settings):
    result=[dict(name='control',channel='control',coefficient=0.)]
    for key,change in settings['scale'].items():
        if not np.isfinite(change) or change<=0.:
            raise ValueError('Perturbations must be positive and finite')
        for sign in ([1] if key=='coat' else [-1,1]):
            result.append(dict(name=key+('_hi' if sign>0 else '_lo'),channel=key,
                          coefficient=sign*change))
    return result


def validate_schedule(params):
    if (len(params)<2 or params[0].get('name')!='control' or params[0]['coefficient']!=0.
         or len({r['name'] for r in params})!=len(params)):
        raise ValueError('Invalid control exposure or redundant samples')
    for kind in {x['channel'] for x in params[1:]}:
        values=[x['coefficient'] for x in params if x['channel']==kind]
        if kind=='coat' and len(values)==1 and values[0]>0.:
            continue
        if len(values)!=2 or min(values)>=0. or abs(sum(values))>1.e-6:
            raise ValueError('Expected bracketing for '+kind)


def capture(parent,folder,settings=OPT):
    work=folder/'skin_response'
    work.mkdir(exist_ok=True,parents=True)
    params=schedule(settings)
    validate_schedule(params)
    sig=dict(source=digest(parent/'portrait.blend'),settings=settings,probes=params)
    meta=work/'experiments.json'
    if meta.is_file() and read(meta)!=sig:
        raise ValueError('Skin control changed. Archive dependent measurements')
    write(meta,sig)
    if not (work/'complete.json').is_file():
        blender('skin-response','probe_response',work,file=parent/'portrait.blend',log=folder/'scan.log')
    record=read(work/'complete.json')
    if record['source']!=sig['source'] or len(params)!=record['count']:
        raise ValueError('Incomplete set of physical material passes')
    return work


def partition(positions,lip):
    """Soft, partition-of-unity weights in the common anatomical space, in mm."""
    x,y,z=positions.T
    k=abs(x)
    front=smooth((z-29.)/33.)*smooth((y+86.)/18.)*smooth((122.-y)/18.)
    regions={}
    def add(key,weight):
        nonlocal front
        a=front*np.clip(weight,0.,1.)
        regions[key]=a
        front=front-a
    add('lips',lip)
    add('nose',smooth((25.-k)/8.)*smooth((y+12.)/8.2)*smooth((47.-y)/17.)*smooth((z-86.)/17.))
    add('lids',np.exp(-((k-31.)/21.)**4-((y-33.)/15.4)**4))
    add('forehead',smooth((y-47.)/16.)*smooth((71.-k)/22.))
    add('chin',smooth((-y-12.)/23.)*(.56+.44*smooth((54.-k)/15.)))
    add('cheeks',smooth((y+48.)/19.)*smooth((40.-y)/16.)*smooth((73.-k)/19.))
    add('temple',1.)
    return regions


def solve(matrix,target,weight,test,prior,penalty,bounds):
    train=~np.asarray(test,dtype=bool)
    if not train.any() or not test.any() or not np.isfinite(matrix).all() or np.min(weight)<0.:
        raise ValueError('Invalid calibration patches')
    n=len(prior)
    x=matrix[train]
    y=target[train]
    w=weight[train]/np.maximum(1.e-8,np.sum(weight[train]))
    # IRLS with a robust Student-like influence function. Each entry is a
    # response normalised to the measured variability of that feature.
    def loss(p,mask):
        return float(np.average(np.sqrt(.052**2+(matrix[mask]@p-target[mask])**2)-.052,weights=weight[mask]))
    damping=penalty*np.eye(n)
    p=np.array(prior,dtype='d')
    for _ in range(7):
        robust=w/np.sqrt(1.+((x@p-y)/.49)**2)
        design=(x.T*robust)
        h=design@x+damping
        b=design@y+damping@prior
        l=np.linalg.cholesky(h+1.e-10*np.eye(n)).T
        goal=np.linalg.solve(l.T,b)
        fit=least_squares(lambda t:l@t-goal,np.clip(p,*bounds),jac=lambda t:l,
                bounds=bounds,max_nfev=OPT['iterations'],ftol=1.e-9,xtol=1.e-9,gtol=1.e-9)
        p=fit.x
    prev=np.zeros(n)
    old,new=loss(prev,test),loss(p,test)
    return p,dict(train=[loss(prev,train),loss(p,train)],held_out=[old,new],
         compatible=(new<old*.999),blocks=int(np.count_nonzero(test)),condition_number=np.linalg.cond(h))


def display(rgb,camera):
    """EXRs already contain linear values, prior to exposure and the Standard view transform."""
    from .regions import srgb
    return np.clip(srgb(rgb*2.**camera['exposure']),0.,1.)**(1./camera['gamma'])


def describe(image,sample,px):
    """Compare colour, diffuse shape and frequency energy without imposing grain phase."""
    from .regions import blur
    image=image.astype('f')
    y=cv.cvtColor(image,cv.COLOR_RGB2GRAY)
    tone=blur(y,2.66*px)
    mid=blur(y,9.67*px)
    low=blur(y,33.*px)
    warmth=blur((image[:,:,0]-image[:,:,2])/(y+.214),3.1*px)
    fine=blur(y,.43*px)-blur(y,1.96*px)
    relief=blur(y,1.64*px)-mid
    high=np.sqrt(blur(fine**2,5.75*px)+.000001)
    medium=np.sqrt(blur(relief**2,7.46*px)+.000002)
    # sRGB units. Band normalisation fixed across reference and every material measurement.
    values=[tone*6.48,(mid-low)*12.1,warmth*4.8,(tone-mid)*14.5,
              high*43.,medium*24.]
    return np.column_stack([field[sample] for field in values])


def support(parent,view,shape):
    from .regions import inflate,blur,masks
    from .generate_textures import load_level
    from .raster import rasterize,interpolate
    from .face_model import triangulate
    from .reconstruct_face import restore
    from .reflectance import protected
    h,w=shape
    ms=masks(view)
    cam=restore(CP/'03_relief')[0].cameras[0]
    scale=view['row']['face_width_px']/710.
    v,_,q,_=load_level(0,1)
    v+=np.load(parent/'delta.npy')
    tri=triangulate(q[:11144*4])
    xy=(cam.project(v)+.5)*[w/cam.w,h/cam.h]-.5
    _,ix,b=rasterize(xy,tri,cam.depth(v),w,h,True)
    pos=interpolate(v,tri,ix,b)
    occluder=np.maximum.reduce([ms[k] for k in ('frame','brow','eyes','nostrils','scalp')])
    mask=ms['skin']*(1.-inflate(occluder,6.6*scale))
    mask*=1.-.78*inflate(protected(view),3.7*scale)
    mask*=1.-smooth((ms['lip']-.31)/.52)*(1.-ms['lip'])
    support=cv.resize(blur(mask,2.24*scale),(w,h))
    # Exclude dark chin stubble, clipped highlights, the interior of the mouth, and nostrils.
    digital=view['rgb']
    saturation=smooth((248.-digital.max(axis=2).astype('f'))/21.)
    black=smooth((digital.mean(axis=2).astype('f')-21.)/32.)
    support*=cv.resize(black*saturation,(w,h))
    support*=ix>=0
    y,x=np.mgrid[:h,:w]
    sample=(support>.115)&(x%3==1)&(y%3==1)
    labels=partition(pos[sample],cv.resize(ms['lip'],(w,h))[sample])
    coverage=np.array(pos[sample],copy=False)
    u,t,z=coverage.T
    # Zeros here keep hair and lip effects out of the skin estimate.
    labels['chin']*=.16+.84*smooth((abs(u)-13.)/22.)
    stride=max(9,round(OPT['block_px']*scale*w/cam.w))
    check=(((y[sample]//stride)*13+7*(x[sample]//stride))%9)<3
    return sample,labels,support[sample],check,scale*w/cam.w


def extract_control(path,camera):
    a=cv.imread(str(path),-1)
    if a is None or not np.isfinite(a).all() or np.max(a)<=.02:
        raise ValueError('Invalid shader response in '+str(path))
    return display(a[:,:,2::-1],camera)


def calibrate(path,parent,view,settings=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    cv.setNumThreads(6)
    camera=read(parent/'params.json')['camera']
    control=extract_control(path/'control.exr',camera)
    h,w=control.shape[:2]
    active,labels,trust,test,px=support(parent,view,(h,w))
    prev=load_rgb(parent/'matched.png',(w,h))
    diff=np.abs(prev[active]-control[active])
    if np.median(diff)>.04:
        raise ValueError('Material control is inconsistent with the source portrait')
    photo=cv.resize(view['rgb'].astype('f')/255.,(w,h),interpolation=cv.INTER_AREA)
    target=describe(photo,active,px)
    base=describe(control,active,px)
    # Upper frequency energy includes JPEG, demosaicing and sharpening. Match
    # only a fraction of this difference as texture or micro-normal variation.
    target[:,4:]*=[.69,.90]
    keys=list(settings['scale'])
    columns=[]
    for key in keys:
        def observe(tag):
            return describe(extract_control(path/(key+tag+'.exr'),camera),active,px)
        plus=observe('_hi')
        if key=='coat':
            sensitivity=plus-base
        else:
            minus=observe('_lo')
            sensitivity=(plus-minus)*.5
        columns.append(sensitivity)
    matrix=np.stack(columns,-1)
    desired=target-base
    feature_weight=np.array([.73,1.03,.64,.87,.83,.81])
    result={}
    normalized={}
    details={}
    change=np.zeros_like(target)
    for kind,probability in labels.items():
        mask=probability*trust
        keep=mask>.079
        prior=np.array(settings['prior'][kind])
        if np.sum(keep)<settings['min_samples']//9 or test[keep].sum()<22:
            result[kind]=dict(compatible=False,reason='insufficient visible support',sites=np.sum(keep))
            normalized[kind]=prior
            continue
        count=int(keep.sum())
        fit,report=solve(matrix[keep].reshape(-1,len(keys)),desired[keep].ravel(),
                  (mask[keep,None]*feature_weight).ravel(),np.repeat(test[keep],len(feature_weight)),
                  prior,settings['regularization'],settings['bounds'])
        # Keep the physiological prior whenever the response does not transfer.
        if report['compatible']:
            corrected=.86*fit+.14*prior
        else:
            corrected=prior
        normalized[kind]=corrected
        change+=probability[:,None]*(matrix@corrected)
        report.update(prior=prior,fit=fit,used=corrected,sites=count,weight=mask[keep].sum(),
              previous=np.average(base[keep],axis=0,weights=mask[keep]),
              target=np.average(target[keep],axis=0,weights=mask[keep]),
              sensitivity=np.average(matrix[keep],axis=0,weights=mask[keep]))
        result[kind]=report
    estimate=np.zeros((h,w,3),'f')
    estimate[active]=np.clip(.5+change[:,[0,2,4]]*[1.81,2.54,1.71],0.,1.)
    png(path/'relative_response.png',estimate)
    report=dict(control_error_q50_q95=np.percentile(diff,[50,95]),illuminant=parent.name,
                details=result,normalized=normalized,keys=keys,calibrated_regions=sum(r['compatible'] for r in result.values()),
                frequencies=['tone','broad','chroma','local','fine RMS','mid RMS'],
                units='Each coefficient is measured in steps of the bracketing interval.',
                validation='Disjoint image blocks for selecting local parameters, all from a single camera.')
    write(path/'calibration.json',report)
    return report


def transfer(pos,lip,exterior,deltas,material,opt):
    """Evaluate gains in canonical coordinates. Tangent strength and oil film are absolute values."""
    keys=['roughness','specular','subsurface','tangent','pores','coat']
    if list(opt['scale'])!=keys:
        raise ValueError('Order of fitted parameters must match the material channels')
    factors=np.array([opt['scale'][key] for key in keys],dtype='f')
    baseline=np.array([material['roughness'],material['specular'],material['subsurface'],
                        1.,material['pores']['strength'],1.],dtype='f')
    offset=np.zeros((len(pos),len(keys)),'f')
    for label,mask in partition(pos,lip).items():
        if label not in deltas:
            continue
        offset+=(mask*exterior)[:,None]*np.array(deltas[label],'f')
    return np.array([1.,1.,1.,material['normal'],1.,0.],'f')+offset*(factors/baseline)


def update_maps(parent,folder,cfg,normalized,settings):
    from .intrinsic import atlas_positions,exterior_mask,atlas_image
    from .mesh_audit import match_seams
    from .generate_textures import load_level,png,pad,_gutter
    from .common import TEX
    valid,pos=atlas_positions()
    ext=exterior_mask(valid)
    m=cfg['material']
    def read_mask(name):
        path=parent/(name+'.png')
        if not path.is_file():
            path=TEX/path.name
        data=cv.imread(str(path),-1)
        return data[valid].astype('f')/np.iinfo(data.dtype).max
    lip=read_mask('lip')
    coeff=np.empty((len(pos),6),'f')
    for start in range(0,len(pos),397727):
        i=np.s_[start:start+397727]
        coeff[i]=transfer(pos[i],lip[i],ext[i],normalized,m,settings)
    indices=_gutter(valid,23)
    _,_,q,u=load_level(0,1)
    def emit(name,pixels):
        masked=pad(atlas_image(valid,pixels),valid,23,indices)
        values=match_seams(q,u,masked,8.)
        png(folder/(name+'.png'),values,16)
    record={}
    for index,key in [(0,'roughness'),(1,'specular'),(2,'subsurface'),(4,'pores')]:
        previous=read_mask(key)
        next_value=np.clip(previous*coeff[:,index],.0,1.)
        emit(key,next_value)
        if key=='roughness':
            rough=next_value
        record[key]=dict(mean_absolute_change=np.mean(abs(next_value-previous)),minmax=np.percentile(next_value,[0,100]))
    # Pack unrelated scalar inputs as linear, never colour-corrected, channels.
    film=np.column_stack([coeff[:,3],coeff[:,5],np.full(len(pos),settings['coat_roughness'],'f')])
    emit('film',film)
    file=folder/'film.png'
    m['epidermis']=dict(map=file.relative_to(CP).as_posix(),sha=digest(file),ior=settings['coat_ior'],
          channels=['tangent_normal_strength','coat_weight','coat_roughness'])
    cfg.update(final_finish=True)
    return dict(maps=record,oil_weight_max=film[:,1].max(),tangent_range=np.percentile(film[:,0],[0,100]))


def proposal(parent,folder,cfg,view):
    """Calibrate six skin parameters on the actual subject and recovered illumination using Cycles response differences. Transfer stable tissue responses across UV islands."""
    path=capture(parent,folder)
    report=calibrate(path,parent,view)
    calibration=report['normalized']
    cfg['quality']=OPT['samples']
    stats=update_maps(parent,folder,cfg,calibration,OPT)
    return dict(**stats,fit=calibration,parameters=report['keys'],valid=report['calibrated_regions'],
                control_error_q50_q95=report['control_error_q50_q95'],settings=OPT)


def criterion(parent,folder,before,after):
    report=read(folder/'skin_response/calibration.json')
    keys=['forehead','cheek_left','cheek_right','periocular','nose','lips','skin']
    def evaluate(stats):
        return np.array([stats['regions'][k]['delta_e76'] for k in keys])
    a,b=evaluate(before),evaluate(after)
    stable=report['calibrated_regions']>=4
    return stable and b.mean()<a.mean()+.14 and b[-1]<a[-1]+.12,dict(
        regions=keys,prior=a,actual=b,stable=stable,held_out={k:r.get('held_out') for k,r in report['details'].items()})
