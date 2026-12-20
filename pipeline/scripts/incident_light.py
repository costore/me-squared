"""Compare single-dome diffuse/glossy illumination with the fitted photographic lights."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
from . import window_transport as wt
from .common import ROOT,OUT,MODELS,read,write,digest

CFG=read(ROOT/'configs/incident-light.json')
PROBE=ROOT/'scripts/probe_incident_light.py'
INDEX=wt.INDEX


def certify(measured,expected):
    if (measured.shape!=expected.shape or measured.ndim!=2 or measured.shape[1]!=3 or len(expected)<4
       or not np.isfinite([measured,expected]).all() or expected.min()<=0 or measured.min()<=0):
        raise ValueError('Invalid radiometry or direction count')
    relative=np.abs(measured/expected-1.)
    high=float(relative.max())
    mean=float(relative.mean())
    return dict(max_relative=high,mean_relative=mean,ok=high<CFG['card']['max_relative']
          and mean<CFG['card']['mean_relative'])


def update(sample,target,fit):
    if (sample.shape!=target.shape or sample.ndim!=2 or sample.shape[1]!=3 or fit.dtype!=bool
       or fit.shape!=(len(sample),) or min(fit.sum(),(~fit).sum())<24 or
       np.min(sample)<=0 or np.min(target)<=0 or not np.isfinite([sample,target]).all()):
        raise ValueError('Invalid paired photometry')
    weight=np.array([.2126,.7152,.0722])
    delta=np.log(target)-np.log(sample)
    estimate=np.median(delta[fit],axis=0)
    ratio=float(np.clip(np.exp(estimate@weight),*CFG['exposure_bound']))
    tint=np.clip(np.exp(estimate)/ratio,1.-CFG['max_color_change'],1.+CFG['max_color_change'])
    def cost(diff,group):
        errors=np.abs(diff[group])@weight
        return float(np.median(errors)*.63+np.quantile(errors,.85)*.37)
    residual=delta-np.log(tint*ratio)
    return dict(ratio=ratio,tint=tint.tolist(),fit_before=cost(delta,fit),held_before=cost(delta,~fit),
           fit=cost(residual,fit),held=cost(residual,~fit))


def better(old,new):
    p=CFG['guards']
    return (new['held']<old['held']*(1.-p['min_improvement']) and new['fit']<old['fit']
       and new['identity']>=old['identity']-p['max_identity_drop']
       and new['mp']<old['mp']+p['max_mp_increase']
       and new['eyes']<old['eyes']+p['max_eye_increase'] and new['skin']<old['skin']+p['max_skin_increase']
       and new['burn']<p['max_burn'] and new['shadow']<p['max_shadow'])


def design():
    screen=read(INDEX/'screen.json')
    root=ROOT/screen['directory']
    doc=root/'observations.json'
    evidence=read(doc)
    if (digest(doc)!=screen['sha'] or evidence['inputs']['worker']!=digest(wt.__file__)
       or evidence['inputs']['pose']!=digest(OUT/'edit.json')
       or evidence['inputs']['design']!=wt.OPT or digest(root/'points.npz')!=evidence['files']['points']
       or any(v['accepted']!=screen['observations'][k] for k,v in evidence['rooms'].items())):
        raise ValueError('Different pose or lighting screen')
    return root,screen,evidence


def meter():
    import cv2 as cv
    from .journal import signature
    from .runtime import blender
    root,screen,evidence=design()
    controls={}
    opts=CFG['card']
    for k,proposals in screen['observations'].items():
        desc=wt.OPT['rooms'][k]
        choice=proposals[0]
        plan=dict(worker=digest(PROBE),light=dict(**choice,**desc),card=opts,screen=screen['sha'])
        directory=root/'card'/signature(None,plan,[])[:14]
        script=directory/'setup.json'
        if not script.exists():
            write(script,plan)
        if read(script)!=plan or digest(MODELS/'lighting'/desc['file'])!=desc['sha256']:
            raise ValueError('Different radiometer or room')
        measured=directory/'measured.json'
        if not measured.exists():
            blender('Meter panorama '+k,'probe_incident_light',script,log=directory/'cycles.log')
        result=read(measured)
        if (result['source']!=digest(script)
            or any(digest(directory/name)!=sha for name,sha in result['files'].items())
            or digest(root/(k+'.npz'))!=evidence['files'][k]):
            raise ValueError('Unverified light observations')
        n=np.asarray(opts['normals'],float)
        with np.load(root/(k+'.npz')) as info:
            energy=np.roll(info['lobes'],choice['bin'],axis=1).reshape(-1,3)
        vec=wt.directions(wt.OPT['rows'],wt.OPT['columns'])
        strength=np.maximum(0.,n@vec.T)@energy*(4./len(vec))
        expected=strength*choice['gain']*choice['tint']*opts['albedo']
        values=[]
        for i in range(len(n)):
            im=cv.imread(str(directory/f'card-{i}.exr'),-1)
            if im is None or im.dtype!=np.float32 or im.shape!=(opts['size'],opts['size'],3):
                raise ValueError('Invalid 32-bit radiance observation')
            values.append(im.mean((0,1),dtype=np.float64)[::-1])
        actual=np.array(values)
        result=certify(actual,expected)
        controls[k]=dict(model=expected.tolist(),measured=actual.tolist(),quality=result,
                source=digest(measured),folder=directory.relative_to(ROOT))
        print('Calibrated',k,result,flush=True)
    write(INDEX/'calibration.json',controls)
    if not all(q['quality']['ok'] for q in controls.values()):
        raise ValueError('Environment radiometry failed. Check orientation and transfer.')
    return controls


def shoot(root,key,stage,light,change):
    from .journal import signature
    from .runtime import blender
    doc=read(OUT/'edit.json')
    size=read(wt.CP/'03_relief/fit.json')['cameras'][0]
    plan=dict(source=doc['sha'],worker=digest(ROOT/'scripts/probe_ambient_portrait.py'),
            response=doc['camera_response']['effective'],size=[size['width'],size['height']],
            name=key,stage=stage,settings=CFG[stage],light=light,hardware=digest(PROBE),change=change,
            meter=digest(INDEX/'calibration.json'),selection=digest(INDEX/'screen.json'))
    directory=root/'lighting'/stage/(key+'-'+signature(None,plan,[])[:12])
    def capture_frame(directory):
        spec=directory/'recipe.json'
        if not spec.exists():
            write(spec,plan)
        if read(spec)!=plan:
            raise ValueError('Changed exposure')
        capture=directory/'exposure.json'
        if not capture.exists():
            blender('One-light photograph '+stage+' '+key,'probe_ambient_portrait',spec,
                file=OUT/doc['file'],log=directory/'cycles.log')
        details=read(capture)
        if (details['source']!=digest(spec) or details['model']!=digest(directory/'portrait.blend')
            or details['meta']!=digest(directory/'matched.json') or details['image']!=digest(directory/'matched.png')
            or (light and details['state']['lights'])):
            raise ValueError('Different captured frame')
    return clear_exposure(directory,capture_frame)


def clear_exposure(directory,expose,retries=None):
    """Keep each failed model and shot. Request another complete independent capture."""
    from . import pixel_audit
    if retries is None:
        retries=pixel_audit.OPT['retry']
    for step in range(retries+1):
        expose(directory)
        target=directory/'matched.png'
        check=pixel_audit.file(target)
        if check['ok']:
            return directory
        if step==retries:
            raise ValueError('Bad colour residuals in '+str(target))
        sha=digest(target)
        successor=directory.with_name(directory.name+'-repeat-'+sha[:12])
        note=directory/'color-failure.json'
        entry=dict(sha=sha,mask=check,next=successor.name)
        if not note.is_file():
            write(note,entry)
        if read(note)!=entry:
            raise ValueError('Inconsistent retry log')
        directory=successor
    raise ValueError('Invalid retries')


def initial(room,proposal):
    opt=wt.OPT['rooms'][room]
    if digest(MODELS/'lighting'/opt['file'])!=opt['sha256']:
        raise ValueError('Changed HDR source')
    item={k:proposal[k] for k in ('tint','yaw','gain')}
    return dict(**opt,**item)


def schedule(screen):
    trials={'control':(None,dict(reason='Published photographic emitter rig'))}
    for k,proposals in screen['observations'].items():
        for p in proposals:
            key=k+'_%03d'%p['bin']
            trials[key]=(initial(k,p),dict(reason='Visibility-constrained fit with spatial reserve',rank=p,room=k))
    return trials


def inspect(directory,root):
    import cv2 as cv
    from .evaluate import evaluate
    from .regions import linear
    info=read(directory/'recipe.json')
    plate=directory/'matched.png'
    shot=read(directory/'exposure.json')
    if shot['image']!=digest(plate) or shot['source']!=digest(directory/'recipe.json'):
        raise ValueError('Changed observation')
    result=directory/'metrics.json'
    if not result.exists():
        evaluate(directory)
    m=read(result)
    bgr=cv.imread(str(plate),-1)
    if (m['render_size']!=list(bgr.shape[1::-1]) or bgr.dtype!=np.uint16
        or m.get('detection_count')!=1 or not m.get('render_landmarks')):
        raise ValueError('A single registered face and a photographic exposure are required')
    rgb=bgr[:,:,::-1].astype('f')/65535.
    h,w=rgb.shape[:2]
    map=info['response']
    sensor=linear(rgb**map['gamma'])/(2.**map['exposure'])
    blurred=cv.GaussianBlur(sensor,(0,0),2.8*h/info['size'][1])
    with np.load(root/'points.npz') as q:
        target=q['reference']
        xy=((q['pixels']+.5)*np.array([w,h])/info['size']-.5).astype('f')
        values=cv.remap(blurred,xy[None,:,:],None,cv.INTER_LINEAR)[0]
        display=cv.remap(rgb,xy[None,:,:],None,cv.INTER_LINEAR)[0]
        response=update(np.maximum(values,.001),target,q['fit'])
    metrics=dict(identity=m['identity_cosine'],mp=m['render_landmarks']['mean_px'],
             skin=m['regions']['skin']['delta_e76'],eyes=m['regions']['eyes']['delta_e76'],
             fit=response['fit_before'],held=response['held_before'],loss=m['loss'],
             burn=float(np.mean(display.max(axis=-1)>.992)),shadow=float(np.mean(display.mean(axis=-1)<.08)))
    inputs=dict(exposure=digest(directory/'exposure.json'),measurement=digest(result),
                panels=digest(directory/'comparison.png'),samples=digest(root/'points.npz'))
    summary=dict(inputs=inputs,proposal=response,observed=metrics,light=info['light'],
          source=directory.relative_to(ROOT),name=info['name'],settings=info['settings'])
    write(directory/'change.json',summary)
    print(info['name'],*(round(v,4) for v in [metrics['fit'],metrics['held'],metrics['identity'],metrics['skin'],
                  response['ratio'],metrics['burn']]),flush=True)
    return summary


def corrected(original):
    source=original['light']
    expected=original['proposal']
    gain=source['gain']*expected['ratio']
    rgb=np.asarray(source['tint'])*np.asarray(expected['tint'])
    if not wt.OPT['gain_limits'][0]<=gain<=wt.OPT['gain_limits'][1]:
        raise ValueError('Unreasonable light gain')
    return dict(source,tint=rgb.tolist(),gain=gain)


def pilots():
    root,screen,evidence=design()
    cases=schedule(screen)
    readouts={}
    for k,(lamp,reason) in cases.items():
        path=shoot(root,k,'pilot',lamp,reason)
        readouts[k]=inspect(path,root)
    write(INDEX/'pilots.json',readouts)
    return readouts


def choices(rows):
    keys=[]
    for k in wt.OPT['rooms']:
        pool=[name for name in rows if name.startswith(k+'_')]
        if not pool:
            raise ValueError('Lighting coverage incomplete')
        keys.append(min(pool,key=lambda name:(rows[name]['observed']['fit'],name)))
    return keys


def crosscheck():
    meter()
    root,screen,_=design()
    initial=pilots()
    cases=schedule(screen)
    def record(k,lighting,change):
        return inspect(shoot(root,k,'held',lighting,change),root)
    control=record('control',*cases['control'])
    table={}
    for k in choices(initial):
        lamp,reason=cases[k]
        a=record(k,lamp,reason)
        b=record(k+'_wb',corrected(initial[k]),dict(reason='Single exposure and white balance estimated on pilot',
                   subset='fit only',source=digest(ROOT/initial[k]['source']/'change.json')))
        a1,b1=a['observed'],b['observed']
        use=better(a1,b1)
        preferred=b1 if use else a1
        table[k]=dict(absolute=a,corrected=b,retain_adjustment=use,
            beats_original=better(control['observed'],preferred),
            held_change=b1['held']-a1['held'],skin_change=b1['skin']-a1['skin'],
            identity_change=b1['identity']-a1['identity'])
    result=dict(source=digest(INDEX/'pilots.json'),checks=table,control=control,settings=CFG,
        reserve=screen['held'],fit=screen['fit'])
    write(INDEX/'response.json',result)
    print('Exposure and white balance',[(k,v['retain_adjustment'],v['beats_original'])
                 for k,v in table.items()])
    return result


if __name__=='__main__':
    crosscheck()
