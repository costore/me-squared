"""Separate off-camera light spectra from the tear film and the iris."""
import numpy as np
from .common import ROOT,CP,digest,read,write
from .transport import LUMA
from . import reflected_eye as scan
WORK=CP/'feedback'


def source_index(light,area):
    """Find the emitter responsible for a local red cast."""
    if light.ndim!=4 or light.shape[:2]!=area.shape or area.sum()<40 or light.shape[2]!=3:
        raise ValueError('Invalid lamp decomposition')
    inside=light[area].mean(0)
    chroma=inside[0]-.60*inside[1]-.40*inside[2]
    best=int(np.argmax(chroma))
    if chroma[best]<.00012 or chroma[best]<.28*np.maximum(0.,chroma).sum():
        raise scan.Unavailable('No separable red panel in the lens')
    return best


def neutral(rgb,fraction):
    """Bound each change, maintaining the photometric luminance of the incident spectrum."""
    rgb=np.asarray(rgb,dtype='d')
    if rgb.shape!=(3,) or rgb.min()<=0. or not np.isfinite(rgb).all() or not 0<=fraction<=1.:
        raise ValueError('Invalid emitter colour')
    target=np.average(rgb,weights=LUMA)
    change=target/rgb-1.
    amplitude=min(1.,.709/max(1.e-9,-change.min()),1.179/max(1.e-9,change.max()))
    return 1.+change*fraction*amplitude


def channels(src,folder,view):
    from .incident_layers import pixels
    scan.isolate(src,folder,view)
    path=folder/'linear'
    spec=read(path/'spec.json')
    names={k:v for k,v in spec['sources'].items() if k.startswith('Panel')}
    field=np.stack([pixels(path/(key+'.exr')) for key in names],axis=-1)
    a,b,c,d=spec['box']
    options=scan.OPT
    y,x=np.mgrid[b:d,a:c]
    unit=view['row']['face_width_px']/710.
    center=view['pts'][options['anchor'],:2]+np.asarray(options['inspection_px'])*unit
    area=np.hypot(x-center[0],y-center[1])<=options['radius_px']*unit
    means=field[area].mean(0)
    for j in np.argsort(-means[0])[:6]:
        print('Emitter',list(names.values())[j],means[:,j],flush=True)
    choice=source_index(field,area)
    print('Off-axis spectrum',choice,neutral(means[:,choice],1.),flush=True)
    return dict(names=list(names.values()),index=choice,energy=means[:,choice],
                proof=digest(path/'groups.json'))


OPT=read(ROOT/'configs/glimmer.json')


def improves(a,b,opt=OPT):
    g=opt['guard']
    return (all(b[key]<=a[key]*g[key] for key in ['red','peak','p90'])
            and all(b[key]<=a[key]+g[key] for key in ['mae','eye']))


def recipes(data,opt=OPT):
    out=[]
    for fraction in opt['fractions']:
        power=np.ones((len(data['names']),3))
        power[data['index']]=neutral(data['energy'],fraction)
        out.append(dict(params=[0,0.,0.,0.],power=dict(zip(data['names'],power.tolist(),strict=True))))
    return out


def evaluate(view,frame,opt=OPT):
    import cv2 as cv
    size=frame.shape[1::-1]
    native=view['rgb'].shape[1::-1]
    ratio=np.array(size)/native
    if not np.isclose(ratio[0],ratio[1],rtol=.00071):
        raise ValueError('Different sensor for the lens check')
    settings=scan.OPT
    s=view['row']['face_width_px']/710.
    m=ratio[1]*s
    point=view['pts'][settings['anchor'],:2]
    extent=np.asarray(settings['region']).reshape(-1,2)
    a,b,c,d=np.rint((point+extent*s)*ratio).astype(int).ravel()
    x0,y0=(point+np.array(settings['inspection_px'])*s)*ratio
    y,x=np.mgrid[b:d,a:c]
    radius=settings['radius_px']
    patch=np.hypot(x-x0,y-y0)<radius*m
    w=max(1,round(opt['holdout_block']*m))
    split=(x//w+y//w)%2
    ref=cv.resize(view['rgb'],size,interpolation=cv.INTER_CUBIC)[b:d,a:c].astype('f')/255.
    crop=frame[b:d,a:c]
    scores={}
    for label,mask in [('left_out',split==1),('fit',split==0),('all',np.ones_like(patch))]:
        row=scan.mark(ref,crop,patch&mask,m)
        row['eye']=float(np.mean(abs(crop-ref)[mask]))
        scores[label]=row
    return scores


def compare(src,path,view,opt=OPT):
    from .feedback import load_rgb
    from .emitter_balance import exposure
    from .generate_textures import png
    contribution=channels(src,path,view)
    trials=recipes(contribution,opt)
    folder=exposure(src,path/'search',view,dict(motion=False),trials,opt['seed'],opt['samples'])
    _,_,box,_,_=scan.prepare(view,dict(scan.OPT,resolution=view['rgb'].shape[0]))
    a,b,c,d=box
    rows=[]
    frames=[view['rgb'][b:d,a:c].astype('f')/255.]
    for j in range(len(trials)):
        rgb=load_rgb(folder/f'{j:03d}.png')
        row=evaluate(view,rgb,opt)
        rows.append(row)
        frames.append(rgb[b:d,a:c])
        print('Panel variation',j,row['all'],flush=True)
    png(path/'study.png',np.vstack(frames))
    def score(i):
        row=rows[i]['fit']
        return row['mae']+row['eye']+.21*row['p90']+.086*row['red']+.063*row['peak']
    allowed=[i for i,q in enumerate(rows) if i and improves(rows[0]['fit'],q['fit'],opt)]
    index=min(allowed,key=score,default=0)
    valid=index and all(improves(rows[0][k],rows[index][k],opt) for k in ['left_out','all'])
    record=dict(source=contribution,series=digest(folder/'series.json'),rows=rows,index=index,
                chosen=index if valid else 0,trials=trials)
    write(path/'search.json',record)
    return record


def proof(src,path,view,trials,opt=OPT,cpu=False):
    from .runtime import blender
    from .waterline import border
    from .optical_series import check
    from .production_batches import on
    from .exposure_cache import retain_cpu
    from .feedback import load_rgb
    from .generate_textures import png
    opts=opt['proof']
    cfg=dict(scan.OPT,resolution=opts['height'])
    native,size,box,center,px=scan.prepare(view,cfg)
    padded=(np.array(box)+np.array([-1,-1,1,1])*cfg['margin']).tolist()
    plan=dict(model=digest(src/'portrait.blend'),motion=False,seed=opts['seed'],samples=opts['samples'],
              native=native,resolution=size,trials=trials,box=box,border=border(padded,size))
    doc=path/'plan.json'
    if not doc.exists():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Changed full-size optical comparison')
    record=path/'series.json'
    if not record.exists():
        blender('Lamp spectral validation','probe_glimmer','proof',path,file=src/'portrait.blend',
            log=path/'cycles.log')
    if not check(path,read(record)):
        if cpu:
            raise ValueError('Inconsistent spectral test devices')
        retain_cpu(path)
        with on('CPU'):
            return proof(src,path/'cpu',view,trials,opt,True)
    a,b,c,d=box
    frames,rows=[],[]
    for i in range(2):
        rgb=load_rgb(path/f'{i:03d}.png')
        rows.append(evaluate(view,rgb,opt))
        frames.append(rgb[b:d,a:c].copy())
    png(path/'4k-proof.png',np.vstack(frames))
    test=dict(measurement=digest(record),rows=rows,passed=improves(rows[0]['all'],rows[1]['all'],opt))
    write(path/'comparison.json',test)
    print('4K lens test',test['passed'],[q['all'] for q in rows],flush=True)
    return test


def study(src,folder,view,opt=OPT):
    result=compare(src,folder,view,opt)
    i=result['chosen']
    report=dict(index=i,verified=False,source=digest(folder/'search.json'))
    if i:
        checks=proof(src,folder/'proof',view,[result['trials'][0],result['trials'][i]],opt)
        report.update(verified=checks['passed'],proof=checks,trial=result['trials'][i])
    write(folder/'solution.json',report)
    return report


def proposal(parent,folder,cfg,view):
    """Separate the physical lamp reflected near the limbus. Rebalance its chromaticity at constant predicted luminance. Keep the lens geometry, pigmentation and cornea unchanged. Confirm at two camera resolutions."""
    if not (parent/'optics.npz').exists():
        raise scan.Unavailable('Missing spectacles')
    path=folder/'light'/parent.name
    result=study(parent,path,view)
    if not result['verified']:
        raise scan.Unavailable('No isolated lamp change improved both native and full resolution')
    source=read(path/'search.json')['source']
    emitter=source['names'][source['index']]
    gain=result['trial']['power'][emitter]
    cfg['native']=dict(glimmer=dict(motion=False,trial=result['trial'],guides=digest(folder/'optics.npz')))
    return dict(source=emitter,scale=gain,fraction=OPT['fractions'][result['index']],
                luminance_drift=float((np.asarray(gain)-1.)@(np.asarray(source['energy'])*LUMA)),
                selection=digest(path/'solution.json'),scope='The recovered lamp colour is inferred.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .complexion import consistency
    doc=read(folder/'changes.json')['updates']
    check=folder/'light'/parent.name/'solution.json'
    settings=read(folder/'prepared.json')['statistics']
    if (not read(check)['verified'] or digest(check)!=doc['selection'] or
        read(check)['source']!=digest(check.with_name('search.json')) or
        abs(doc['luminance_drift'])>1.e-6 or settings['drift']>5.e-6 or
        digest(parent/'optics.npz')!=digest(folder/'optics.npz') or
        digest(parent/'albedo.png')!=digest(folder/'albedo.png')):
        raise ValueError('Unrecognised lamp power transfer')
    view=selected()[0]
    rows=[evaluate(view,load_rgb(p/'matched.png')) for p in [parent,folder]]
    flags={k:improves(rows[0][k],rows[1][k]) for k in rows[0]}
    g=OPT['guard']
    d=consistency(parent,folder,before,after,['eyes','glasses','periocular','skin'])
    valid=(all(flags.values()) and d['dino'][1]<=d['dino'][0]*g['dino']
          and d['aligned'][1]>=d['aligned'][0]-g['shared'] and
          d['delta_e'][1,0]<=d['delta_e'][0,0]+g['colour']
          and d['regional'][1,0]<=d['regional'][0,0]*g['eyes'])
    return bool(valid),dict(checks=flags,patches=rows,**d)


def main():
    from .native_pass import perform
    return perform('temporal_transport','glimmer','p202_glimmer',proposal,criterion,
            'front face eye bare_face left45 right45',scan.Unavailable)


if __name__=='__main__':
    main()
