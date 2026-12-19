"""A second optical bracket with the measured undercoat fixed and caps on individual highlights."""
import numpy as np
from .common import CP,ROOT,read,write,digest

WORK=CP/'feedback'
OPT=read(ROOT/'configs/chin-return.json')


def dampen(r,base,wide,tones,chin,excess,config):
    strength,knee,gauge,wing=config
    if (not all(0.<=k<=1. for k in config) or not all(np.all((v>=0.)&(v<=1.))
             for v in [base,tones,chin,excess]) or np.min(r)<=0. or np.min(wide)<=0.):
        raise ValueError('Invalid measured beard control')
    amount=chin*(1.-strength+strength*knee*excess)+wing*(1.-chin)*excess
    bias=1.-np.clip(amount,0.,1.)
    bright=np.maximum(tones-base,0.)
    new_tone=tones-bright*(1.-bias)
    scale=np.clip((1.-bias)*(1.+gauge),0.,1.)*np.clip(bright/.051,0.,1.)
    new_wide=wide-scale[:,None]*np.maximum(wide-r,0.)
    return new_wide,new_tone


def protected(row,opt=OPT):
    q=row['segments']['chin']
    return not row['overshot'] and q['rendered']['bright']<=q['target']['bright']*opt['protect']+opt['margin']


def valid(a,b,opt=OPT):
    from . import beard_lustre as light,follicular as skin
    return bool(all(protected(b[i],opt) for i in ['fit','held']) and light.safe(a,b) and skin.acceptable(a,b))


def choose(rows,opt=OPT):
    allowed=[i for i,v in enumerate(rows) if valid(dict(fit=rows[0]['fit'],held=rows[0]['fit']),
                                                   dict(fit=v['fit'],held=v['fit']),opt)]
    return min(allowed,key=lambda i:rows[i]['fit']['score'],default=0)


def control(spec):
    from .follicular import control as shafts
    from .labial_light import install
    edit=shafts({})
    active=[None]
    def apply(entry):
        kind='candidate' if any(entry['info']['controls']) else 'original'
        if active[0]!=kind:
            if active[0] or kind=='candidate':
                layers=spec[kind]
                install(CP/layers['folder'],dict(channels=layers['channels']))
            active[0]=kind
        return dict(edit(entry),skin=kind)
    return apply


def measure(src,lab,view,opt=OPT):
    from .beard_cut import context,domain
    from .beard_lustre import support
    from .feedback import load_rgb
    from .camera import Camera
    from .transport import LUMA
    prior=WORK/'p164_lustre'
    config=read(prior/'params.json')['native']['follicular']
    if read(prior/'changes.json')['parent']!=src.name:
        raise ValueError('Different beard geometry')
    ctx=context(src,view)
    scaled=CP/config['optics']['file']
    if digest(scaled)!=config['optics']['sha']:
        raise ValueError('Previous beard solution has changed')
    with np.load(scaled) as z:
        p,r,c=z['p'],z['r'],z['c']
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    (a,b,d,e),fields,held,px=domain(view)
    photo=view['rgb'][b:e,a:d].astype('f')/255.@LUMA
    frame=load_rgb(prior/'matched.png')[b:e,a:d]@LUMA
    xy=cam.project(p)-.5-[a,b]
    reliability=support(xy,photo,frame,(~held)*sum(fields.values()),px)
    excess=np.clip((1.-reliability)*1.4,0.,1.)
    bank=[]
    old=read(src/'params.json')['optical_scene']['filament']['beard']
    for i,par in enumerate(opt['choices']):
        if i:
            rad,tone=dampen(ctx['r'],ctx['c'],r,c,ctx['weights'][4],excess,par)
            info=dict(config['optics']['info'],controls=[i],limited=int(np.sum(c-tone>.001)),
                      changed=int(np.sum(np.max(abs(rad-r),1)>.00001)))
            position=p
            material=config['optics']['material']
        else:
            info=dict(controls=[0],roots=len(p))
            position,rad,tone=[ctx[k] for k in ['p','r','c']]
            material={k:old[k] for k in ['pigment','scatter']}
        path=lab/'basis'/f'{i:03d}.npz'
        path.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(path,p=position.astype('f'),r=rad.astype('f'),c=tone.astype('f'))
        bank.append(dict(info=info,sha=digest(path),file=str(path.relative_to(CP)),material=material))
    def plates(path):
        return dict(folder=str(path.relative_to(CP)),channels={k:dict(sha=digest(path/(k+'.png')))
                       for k in config['layers']['channels']})
    return dict(original=plates(src),candidate=plates(prior)),bank


def capture(src,lab,view,opt=OPT):
    from .optical_series import series
    from .beard_cut import domain
    cards,bank=measure(src,lab,view,opt)
    path=series(src,lab/'exposures',view,'chin_return',cards,bank,domain(view)[0],opt['seed'],opt['probe_samples'])
    return dict(path=path,evidence=digest(path/'series.json'),backend=read(path/'series.json')[0]['device'],
                cards=cards,bank=bank)


def study(src,folder,view,opt=OPT):
    from .beard_lustre import score
    from .beard_cut import domain
    from .feedback import load_rgb
    result=capture(src,folder/'response',view,opt)
    (a,b,c,d),fields,held,px=domain(view)
    target=view['rgb'][b:d,a:c].astype('f')/255.
    rows=[]
    for j,step in enumerate(result['bank']):
        image=load_rgb(result['path']/f'{j:03d}.png')[b:d,a:c]
        row=score(target,image,fields,held,px)
        rows.append(row)
        print('Chin',j,*(tuple([round(row[k]['score'],6),row[k]['overshot'],
                 round(row[k]['segments']['chin']['rendered']['bright'],5)]) for k in ['fit','held']),flush=True)
    k=choose(rows,opt)
    report=dict(selected=k,source=src.name,pass_both=valid(rows[0],rows[k],opt),test=rows,calibration=result)
    write(folder/'observations.json',report)
    return report


def proposal(parent,folder,cfg,view):
    """Use measured responses from the rejected whole-face render. Restrict the brightest strands to supported positions and compare each new reflection pattern against both the photo and the starting groom. Reuse the calibrated skin under the beard unchanged."""
    import shutil
    from . import beard_cut
    from .gloss import common_capture,fingerprint
    from .whorl_fit import data
    prior=WORK/'p164_lustre'
    src=WORK/read(WORK/'beard_cut.json')['best']
    common_capture(fingerprint(src),fingerprint(parent))
    if not all(np.allclose(a,b,atol=.000001) for a,b in zip(data(src),data(parent),strict=True)):
        raise beard_cut.InsufficientSupport('Already changed whiskers')
    result=study(src,folder,view)
    if not result['pass_both']:
        raise beard_cut.InsufficientSupport('Second glint control did not preserve enough shape detail')
    k=result['selected']
    entry=result['calibration']['bank'][k]
    layers=read(prior/'params.json')['native']['follicular']['layers']
    for channel,proof in layers['channels'].items():
        asset=channel+'.png'
        if proof['source']!=digest(parent/asset) or proof['sha']!=digest(prior/asset):
            raise ValueError('Unexpected beard material before or after calibration')
        shutil.copyfile(prior/asset,folder/asset)
    beard_cut.persist(folder,cfg,entry)
    cfg['optical_scene']['filament']['beard'].update(entry['material'])
    cfg.update(native=dict(follicular=dict(optics=entry,layers=layers)),quality=OPT['samples'])
    return dict(undercoat=prior.name,calibration=src.name,settings=optical_settings(k),
           record=digest(folder/'observations.json'),sha=entry['sha'],affected=entry['info']['limited'])


def optical_settings(i):
    return dict(index=i,profile=OPT['choices'][i])


def criterion(parent,folder,before,after):
    from .beard_lustre import criterion as compare
    eligible,record=compare(parent,folder,before,after)
    return eligible and valid(record['before'],record['after']),record


if __name__=='__main__':
    from .revision import search
    from .beard_cut import InsufficientSupport
    stage=read(WORK/'beard_lustre.json')
    ready=(stage['initial']==stage['best']==read(WORK/'beard_cut.json')['best']
           and (WORK/'p164_lustre/matched.png').is_file())
    search('brow_power','chin_return','p167_soft_beard',proposal,criterion,
           'front face bare_face left45 right45 left90 right90',
           '' if ready else 'No rejected full-face beard bracket to recalibrate',errors=(InsufficientSupport,))
