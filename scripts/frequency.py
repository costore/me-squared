"""Measure which physical skin channels contribute contrast in the resolved photographic band."""
from pathlib import Path
import numpy as np
from .common import CP,ROOT,digest,read,write

OPT=read(ROOT/'configs/frequency.json')


def projection(shape,rect,zoom):
    w,h=shape
    a,b,c,d=rect
    if (zoom<1 or int(zoom)!=zoom or not 0<=a<c<=w or not 0<=b<d<=h):
        raise ValueError('Unsupported zoom or invalid crop')
    return w*zoom,h*zoom,[int(v*zoom) for v in rect]


def footprint(valid,center,extent):
    import cv2 as cv
    width,height=extent
    if min(width,height)<20 or width>valid.shape[1] or height>valid.shape[0]:
        raise ValueError('Patch does not fit on subject')
    total=cv.integral(valid.astype('uint8'),sdepth=cv.CV_32S)
    area=total[height:,width:]+total[:-height,:-width]-total[:-height,width:]-total[height:,:-width]
    if area.max()<.92*width*height:
        raise ValueError('Insufficient visible tissue to measure frequency response')
    y,x=np.where(area>=area.max())
    i=np.argmin((x+width*.5-center[0])**2+(y+height*.5-center[1])**2)
    a,b=int(x[i]),int(y[i])
    return [a,b,a+width,b+height]


def windows(view,opt):
    from .evaluate import sample_regions
    masks=sample_regions(view)
    unit=view['row']['face_width_px']/710.
    result={}
    for key,spec in opt['patches'].items():
        center=view['pts'][spec['anchor'],:2]+np.array(spec['offset'])*unit
        extent=[int(round(z*unit)) for z in spec['extent']]
        m=masks[key]&masks['skin']
        result[key]=footprint(m,center,extent)
    return result


def controls(opt):
    return [dict(name='calibrated',diagnostic=False)]+[dict(row,diagnostic=True)
             for row in opt['ablate']]+[dict(row,diagnostic=False) for row in opt['trials']]


def stats(y):
    """Contrast per octave, directional imbalance and the variability of the local response.

    Statistics measured at native photograph sampling units. The top band
    includes demosaicing, compression and photographic noise.
    """
    import cv2 as cv
    y=np.array(y,'f')
    if y.ndim!=2 or min(y.shape)<18 or not np.isfinite(y).all():
        raise ValueError('Insufficient samples for spectral statistic')
    tone=np.log(np.maximum(.01,.092+y))
    power=[];anisotropy=[];local=[]
    def gauss(a,size):
        return cv.GaussianBlur(a,(0,0),size)
    a=tone
    for sigma in (.64,1.16,2.04,3.85,7.1):
        b=gauss(tone,sigma)
        band=a-b
        power.append(np.sqrt(.000005+np.mean(band**2)))
        gx=cv.Sobel(band,cv.CV_32F,1,0,ksize=1)
        gy=cv.Sobel(band,cv.CV_32F,0,1,ksize=1)
        scale=3.19+sigma
        def normalize(x):
            return gauss(x,scale)
        force=normalize(gx**2+gy**2)
        orientation=np.sqrt(normalize(gx**2-gy**2)**2+4.*normalize(gx*gy)**2)
        anisotropy.append(np.mean(orientation/(.000012+force)))
        rms=np.sqrt(normalize(band**2)+.000006)
        local.append(np.std(rms)/np.maximum(1.e-5,np.mean(rms)))
        a=b
    return dict(power=power,anisotropy=anisotropy,distribution=local,mean=y.mean(),white=np.mean(y>.987))


def delta(target,prediction):
    weight=np.array([.144,.248,.306,.198,.104])
    ratio=np.array(prediction['power'])/target['power']
    power=np.dot(abs(np.log(ratio)),weight)
    texture=np.dot(abs(np.subtract(target['distribution'],prediction['distribution'])),weight)
    direction=np.dot(abs(np.subtract(target['anisotropy'],prediction['anisotropy'])),weight)
    mid=abs(target['mean']-prediction['mean'])
    return dict(loss=power+.71*texture+.73*direction+1.93*mid,mid=mid,
                ratio=ratio,contrast=power,texture=texture,direction=direction)


def choose(rows,opt):
    start=rows[0]
    allowed=[i for i,r in enumerate(rows) if not r['control']['diagnostic'] and
            r['mid']<=start['mid']+opt['mid_guard'] and r['held']<start['held']*opt['local_guard']]
    best=min(allowed or [0],key=lambda i:.57*rows[i]['loss']+.43*rows[i]['held'])
    return best if rows[best]['loss']<start['loss']*(1.-opt['min_gain']) else 0


def capture(parent,folder,view,opt=OPT):
    from .runtime import blender
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'job.json'
    source=parent/'portrait.blend'
    job=dict(sha=digest(source),opt=opt,patch=windows(view,opt),size=list(view['rgb'].shape[1::-1]))
    if path.exists() and read(path)!=job:
        raise ValueError('Discard stale skin probes before re-running')
    write(path,job)
    state=folder/'finished.json'
    if not state.exists():
        blender('macro-channels','probe_frequency',folder,file=source,log=folder/'macro.log')
    settings=read(state)
    if settings['job']!=digest(path) or any(digest(folder/f)!=d['digest'] for f,d in settings['regions'].items()):
        raise RuntimeError('Changed diagnostic exposures')
    return job


def image(path):
    import cv2 as cv
    from .transport import LUMA
    im=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if im is None or im.dtype!=np.uint16 or im.ndim!=3:
        raise ValueError('Expected a colour 16 bit region')
    return im[:,:,2::-1].astype('f')@np.asarray(LUMA,'f')/65535.


def compare(view,folder,job):
    import cv2 as cv
    from .transport import LUMA
    opt=job['opt']
    rows=[]
    photo=view['rgb'].astype('f')@np.asarray(LUMA,'f')/255.
    for i,item in enumerate(controls(opt)):
        patches={}
        for label,(a,b,c,d) in job['patch'].items():
            x=photo[b:d,a:c]
            raw=image(folder/('%s_%02d.png'%(label,i)))
            if tuple(raw.shape)!=(opt['zoom']*(d-b),opt['zoom']*(c-a)):
                raise ValueError('Pose or crop size changed')
            y=cv.resize(raw,(c-a,d-b),interpolation=cv.INTER_AREA)
            pad=int(min(6,x.shape[0]*.1))
            keep=np.s_[pad:-pad,pad:-pad]
            ref=stats(x[keep])
            prediction=stats(y[keep])
            quantile=delta(ref,prediction)
            edges=[slice(0,x.shape[1]//2),slice(x.shape[1]//2,None)]
            check=[delta(stats(x[keep][:,k]),stats(y[keep][:,k])) for k in edges]
            patches[label]=dict(target=ref,downsampled=prediction,zoomed=stats(raw),**quantile,
                          training=check[0]['loss'],validation=check[1]['loss'])
        def average(k):
            return float(np.mean([d[k] for d in patches.values()]))
        rows.append(dict(index=i,control=item,loss=average('training'),
                  held=average('validation'),global_loss=average('loss'),mid=average('mid'),regions=patches))
    selected=choose(rows,opt)
    result=dict(probes=rows,choice=selected,photo_area=job['patch'],
          scale=opt['zoom'],units='Measurements after downsampling the supersampled Cycles renders to the photograph. Higher bands also provided as diagnostics only.')
    write(folder/'assessment.json',result)
    return result


LAB=CP/'29_spectrum'


def material_change(mat,row):
    from copy import deepcopy
    if row.get('diagnostic',False) or not set(row)<={'name','diagnostic','micro','pore','grain','frequency','rough'}:
        raise ValueError('Ablations cannot be used to create a face')
    change=deepcopy(mat)
    change['micro']*=row.get('micro',1.)
    if 'rough' in row:
        change['roughness']*=row['rough']
    data=change['pores']
    data['strength']*=row.get('pore',1.)
    data['fine_noise']*=row.get('grain',1.)
    data['spacing_mm']/=row.get('frequency',1.)
    if not (0.<change['micro']<=1. and 0.<data['strength']<=1. and 0.<data['fine_noise']<1.):
        raise ValueError('Would exceed calibrated shading or interpolation range')
    return change


def proposal(parent,folder,cfg,view):
    """Calibrate pore spacing, density of fine grain and tangent field intensity under the photo light. Exclude every diagnostic deletion from consideration."""
    work=read(LAB/'assessment.json')
    fit=work['probes'][work['choice']]
    if not work['choice'] or read(LAB/'job.json')['sha']!=digest(parent/'portrait.blend'):
        raise ValueError('No valid supersampled response for this portrait')
    cfg['material']=material_change(cfg['material'],fit['control'])
    cfg['quality']=OPT['samples']
    return dict(estimate=fit,previous=work['probes'][0],assessment=digest(LAB/'assessment.json'))


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    view=selected()[0]
    work=read(LAB/'assessment.json')
    chosen=work['probes'][work['choice']]
    initial=work['probes'][0]
    calibration=capture(folder,folder/'optics',view,dict(OPT,ablate=[],trials=[]))
    observed=compare(view,folder/'optics',calibration)['probes'][0]
    # Re-render through the final node tree. A profile must still win when the measurement
    # switches are absent. The original matched frame is an independent render too.
    score=consistency(parent,folder,before,after,list(calibration['patch']))
    ok=(observed['global_loss']<initial['global_loss'] and observed['held']<initial['held']*OPT['local_guard']
        and observed['mid']<=initial['mid']+OPT['mid_guard'] and
        score['dino'][1]<score['dino'][0]*1.019 and score['aligned'][1]>score['aligned'][0]-.0085)
    return bool(ok),dict(initial=initial,forecast=chosen,measured=observed,**score)


def main():
    import sys
    from .feedback import WORK
    from .analyze_photos import selected
    from .surface_pass import search
    folder=WORK/read(WORK/'deblocked.json')['best']
    reason=''
    view=selected()[0]
    LAB.mkdir(exist_ok=True)
    try:
        windows(view,OPT)
    except ValueError as exc:
        reason=str(exc)
    if not reason:
        job=capture(folder,LAB,view)
        analysis=compare(view,LAB,job)
        if not analysis['choice']:
            reason='None of the physically retained pore profiles beat the current envelope at supersampled resolution'
    write(LAB/'decision.json',dict(source=folder.name,skipped=reason))
    return search(sys.modules[__name__],'deblocked','spectrum','p116_scale',
                  'front skin eye bare_face left45',reason)


if __name__=='__main__':
    main()
