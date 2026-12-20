"""Choose a studio lighting setup on the fixed surface, then correct exposure from real proof renders."""
import copy,argparse
from pathlib import Path
import time
import cv2 as cv
import numpy as np
from .common import CP,OUT,ROOT,read,write,digest
from .runtime import blender,python
from .feedback import load_rgb
from .evaluate import sample_regions
from .analyze_photos import selected


WORK=CP/'16_portraits'
CFG=read(ROOT/'configs/portraits.json')


def reflex(image,inside):
    """Statistics in the visible corneal aperture of a calibrated, matched view."""
    if inside.sum()<16:
        raise ValueError('Iris support is too small to measure glints')
    y=image@np.array([.27,.64,.09],'f')
    black=float(np.median(y[inside]))
    spec=(y>black+.085)&inside
    count,_,stats,_=cv.connectedComponentsWithStats(spec.astype('u1'),connectivity=8)
    largest=0 if count==1 else stats[1:,cv.CC_STAT_AREA].max()
    return dict(median=black,active=spec.sum()/inside.sum(),cluster=largest/inside.sum(),
                peak=np.percentile(y[inside],99.45),near_black=np.mean(y[inside]<.015))


def reflection_cost(actual,reference):
    a,b=actual,reference
    # A controlled glint is desirable in the studio. Reserve most of the
    # iris for visible pigment and allow slightly brighter lights than in the phone shot.
    lo,hi=max(.004,.46*b['active']),max(.075,b['active']*1.52)
    broad=max(.0,a['active']-hi)+max(.0,a['cluster']-max(.041,1.52*b['cluster']))
    visibility=abs(a['median']-b['median'])+.19*max(0.,a['near_black']-b['near_black'])
    return .27*broad+.24*max(.0,lo-a['active'])+.081*visibility+.029*max(.0,.21-a['peak'])


def eye_score(view,image):
    from .regions import masks
    inside=masks(view)['eyes']>.51
    current=[]
    for record in read(CP/'06_features/fit.json')['eyes']:
        x,y,r=record['observed']
        u,v=np.ogrid[:inside.shape[0],:inside.shape[1]]
        area=(np.hypot(u-y,v-x)<.91*r)&inside
        if area.sum()<18:
            continue
        actual=reflex(image,area)
        ref=reflex(view['rgb'].astype('f')/255.,area)
        current.append(dict(side=record['side'],value=actual,photo=ref,cost=reflection_cost(actual,ref)))
    return current, np.mean([x['cost'] for x in current]) if current else 0.


def values(image,masks):
    answer={}
    gray=cv.cvtColor(image.astype('f'),cv.COLOR_RGB2GRAY)*255.
    for name in ('skin','forehead','eyes','lips','cheek_left','cheek_right'):
        samples=gray[masks[name]]
        channel=image[masks[name]]
        if len(samples)<8:
            raise ValueError('Too few samples for '+name)
        p5,mid,p95=np.percentile(samples,[5.,50.,95.])
        answer[name]=dict(median=mid,range=p95-p5,p05=p5,p95=p95,white=np.mean(channel.max(1)>=.992),
                          black=np.mean(samples<6.),pixels=len(samples))
    return answer


def portrait_cost(identity,current,target):
    # Studio contrast has room for interpretation. Only soft penalties on a
    # handful of tonal statistics, no requirement for pixel-matched lighting.
    if identity is None:
        return 4.
    loss=(1.-identity)*.62
    for key,amount in [('skin',.62),('forehead',.17),('eyes',.18),('lips',.11),
                       ('cheek_left',.12),('cheek_right',.12)]:
        actual=current[key]
        goal=target[key]
        loss+=amount*(.34*abs(actual['median']-goal['median'])/255.
                       +.41*abs(actual['range']-goal['range'])/255.)
        loss+=amount*(1.5*actual['white']+.42*max(0.,actual['black']-goal['black']))
    return float(loss)


def correct(previous,measured,ref,opt,scale):
    x=copy.deepcopy(previous)
    mix=opt['skin_median_mix']
    target=(1.-mix)*opt['skin_mid']+mix*ref['skin']['median']
    m=measured['skin']
    exposure=np.clip(2.45*np.log2(max(.37,target/max(m['median'],1.))),-.32,.32)
    requested=opt['skin_span']*(1.-opt['skin_range_mix'])+ref['skin']['range']*opt['skin_range_mix']
    contrast=np.clip((requested-m['range'])/max(55.,requested),-.42,.53)
    darkness=np.clip(np.log2(max(.47,ref['eyes']['median']/max(1.,measured['eyes']['median']))),-.32,.43)
    eyes=darkness*opt['eye_mix']
    clip=measured['forehead']['white']
    x['exposure']=float(np.clip(x['exposure']+scale*(exposure-.61*clip),-opt['max_exposure'],opt['max_exposure']))
    # A brighter low card fills the orbital shadows. A higher key-to-fill
    # ratio preserves contour, with the rim kept within sensor limits.
    mult=dict(Softbox=1.+scale*(contrast*.48-.46*clip),Bounce=1.+scale*(eyes-.38*contrast),
              Strip=1.-scale*(.19*exposure+.76*clip),Kicker=1.-scale*(.22*exposure+.46*clip))
    for name,factor in mult.items():
        x['lights'][name][2]*=float(np.clip(factor,.73,1.35))
    lift=float(np.clip(1.+scale*(.46*eyes-.49*contrast),.75,1.22))
    x['environment']*=lift
    return x


def one(source,base,profile,view,reference,spec,proposal):
    name=profile['name']
    place=base/name
    place.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    request=dict(profile=profile,render=spec['render'])
    if (place/'params.json').is_file() and read(place/'params.json')!=request:
        raise RuntimeError('Studio parameters changed at '+str(place))
    write(place/'params.json',request)
    from .pixel_audit import guarantee
    from .studio_hair import guard
    exposures=[place/(key+'.png') for key in spec['render']['sizes']]
    def expose(_):
        blender('portrait-'+name,'photography',place,file=source,log=place/'cycles.log')
    if (not (place/'scene.json').is_file() or not (place/'portrait.blend').is_file() or
            not all(f.is_file() and f.with_suffix('.json').is_file() for f in exposures)):
        expose(exposures)
    pixels=guarantee(exposures,expose,place/'quality-retries')
    write(place/'pixels.json',pixels)
    doc=read(place/'scene.json')
    if doc['shared_geometry']!=digest(source):
        raise ValueError('A studio iteration belongs to another portrait')
    if not all((place/(k+'.png')).is_file() for k in spec['render']['sizes']):
        raise ValueError('Missing actual Cycles image')
    if not (place/'metrics.json').is_file() or not (place/'comparison.png').is_file():
        python(name+'-compare','evaluate',place,log=place/'compare.log')
    stats=read(place/'metrics.json')
    if not (place/'changes.json').is_file():
        img=load_rgb(place/'matched.png',view['rgb'].shape[1::-1])
        tone=values(img,sample_regions(view))
        cost=portrait_cost(stats['identity_cosine'],tone,reference)
        if spec.get('scalp_meter'):
            stats['hair_light']=guard(view,img)
            cost+=stats['hair_light']['cost']
        patches,eyes=eye_score(view,img)
        cost+=eyes
        if 'eye' in spec['render']['sizes']:
            from .glare import assess
            macro=assess(place)
            stats['macro_catchlight']=macro
            cost+=macro['cost']
            if spec.get('reverse_trace'):
                from .studio_reflex import visibility_cost
                stats['aperture_penalty']=visibility_cost(macro)
                cost+=stats['aperture_penalty']
        if spec.get('paired_controls'):
            from .studio_quality import assess as verify_studio
            stats['single_cost']=cost
            stats['paired']=verify_studio(place,stats)
            cost+=stats['paired']['delta']
        stats.update(tonal_regions=tone,studio_cost=cost,catchlights=patches,
              conditions='Calibrated extrinsics and lens. Illumination and AgX are deliberately different from the fitted capture.')
        write(place/'metrics.json',stats)
        record=dict(name=name,parent=proposal.get('source'),previous=proposal.get('error'),
               scalp=stats.get('hair_light'),
               settings=profile,design=proposal['design'],render=spec['render'],
               result=dict(loss=cost,identity_cosine=stats['identity_cosine'],
                            landmark_px=(stats['render_landmarks'] or {}).get('mean_px'),
                            skin_deltaE=stats['regions']['skin']['delta_e76'],elapsed_s=round(time.monotonic()-start,3)))
        write(place/'changes.json',record)
    print('Light',name,round(stats['studio_cost'],5),'identity',stats['identity_cosine'],flush=True)
    return dict(name=name,result=stats['studio_cost'],identity=stats['identity_cosine'],
                skin=stats['tonal_regions']['skin'])


def run(source,base=WORK,spec=CFG):
    view=selected()[0]
    reference=values(view['rgb'].astype('f')/255.,sample_regions(view))
    logs=[]
    for profile in spec['options']:
        logs.append(one(source,base,profile,view,reference,spec,
                    dict(design='Physical lens, light shapes, direction, exposure, environment and contrast.')))
    best=min(logs,key=lambda r:r['result'])
    count=0
    for i in range(spec['max_adaptive']):
        prev=read(base/best['name']/'params.json')['profile']
        prior=read(base/best['name']/'metrics.json')['tonal_regions']
        opt=correct(prev,prior,reference,spec['target'],.76/(1.+.56*i))
        opt['name']='optical_%02d'%(i+1)
        cur=one(source,base,opt,view,reference,spec,dict(source=best['name'],error=best['result'],
               design='Measured midtone, shadow fill, highlights and contrast correction from the previous Cycles render.'))
        logs.append(cur)
        improved=best['result']-cur['result']
        count=0 if improved>=spec['minimum_gain'] else count+1
        if improved>0.:
            best=cur
        if count>=2:
            break
    for row in logs:
        path=base/row['name']/'changes.json'
        record=read(path)
        write(path,dict(**{**record,'accepted':row['name']==best['name']}))
    design=read(base/best['name']/'params.json')['profile']
    write(base/'selected.json',dict(best=best['name'],profile=design,scores=logs,reference=reference,
            source=digest(source),stop='plateau' if count>=2 else 'budget'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--folder',type=Path,default=WORK)
    args=parser.parse_args()
    run(args.source.resolve(),args.folder.resolve())
