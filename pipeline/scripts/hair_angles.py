"""Measure how the frontal crop and the actual near-temple hair contrast respond."""
import numpy as np
import cv2 as cv
from . import temporal_rays as design
from .common import ROOT,CP,OUT,REPORT,read,digest,write
from .journal import signature

OPT=design.OPT
PAGE=design.PAGE
G=OPT['guards']
ANGLES=('right45','right90')


def assess(x,w,level,contrast):
    light=design.measure(x,w,level)
    amplitude=design.measure(x,w,contrast)
    k=np.array(amplitude['centres'])
    values=np.array(amplitude['profile'])
    front=(k>=-6.)&(k<0.)
    mid=(k>=-28.)&(k<-15.)
    tuft=float(values[front].mean())
    behind=float(values[mid].mean())
    return dict(brightness=light['penalty'],light=float(np.mean(light['profile'])),
        reverse=max(0.,tuft-behind),tuft=tuft,mid=behind,levels=light,contrast=amplitude)


def admit(a,b):
    needed={'reference',*ANGLES}
    if set(a)!=needed or set(b)!=needed:
        raise ValueError('All protected views required')
    source=all(b['reference'][k]<=a['reference'][k]*G[k if k!='fit' else 'front']
               for k in ('fit','held','coverage','texture','orientation'))
    def retains(t,q):
        return (q['brightness']<=t['brightness']+G['limit_shadow'] and
                abs(q['light']-t['light'])<=G['max_light'] and q['tuft']>=t['tuft']*G['min_ratio']
                and q['mid']>=t['mid']*G['min_ratio'] and t['reverse']>=G['min_total']
                and q['reverse']<=G['accept']*t['reverse'])
    return bool(source and all(retains(a[k],b[k]) for k in ANGLES))


def roots(points,pose,film):
    x,y=film
    orientation=np.array(pose['camera_matrix'])[:3,:3]
    cam=points[:,[0,2,1]]*[.001,-.001,.001]-pose['position_m']
    rays=cam@orientation
    focal=y*pose['lens_mm']/36.
    if not (rays[:,2]<0).all():
        raise ValueError('Inverted camera')
    return rays[:,:2]*[focal,-focal]/-rays[:,2:]+[x*.5-.5,y*.5-.5]


def plans(source,guide,stage):
    from .analyze_photos import selected
    spec=OPT[stage]
    intervals={}
    section=next(q for q in design.f.tc.targets(selected()[0]) if q['sign']==OPT['sign'])
    with np.load(CP/guide['file']) as z:
        sites=z['points'][0,:,0]
    for key in ['reference',*ANGLES]:
        trace=read(OUT/'renders'/(key+'.json'))
        if trace['request']['source']!=guide['scene'] or trace['version']!=OPT['subject']:
            raise ValueError('Different camera proof')
        if key=='reference':
            h=1707 if stage=='trial' else 3414
            w=round(1280*h/1707)
            s=h/1707
            box=[round(v*s) for v in np.array(section['box'])+[-30,-29,30,30]]
        else:
            h=spec['height']
            w=round(h*.8)
            xy=roots(sites,trace,[w,h])
            border=int(round(h*.017))
            box=np.r_[np.floor(xy.min(0)-border),np.ceil(xy.max(0)+border)].astype(int).tolist()
        a,b,c,d=box
        if not (0<=a<c<=w and 0<=b<d<=h):
            raise ValueError('Off frame')
        lens={k:trace[k] for k in ('eye','camera_matrix','lens_mm','focus_m','gamma','exposure')}
        intervals[key]=dict(size=[w,h],box=box,pose=lens)
    return dict(request=guide,take=spec,cameras=intervals,worker=digest(ROOT/'scripts/probe_hair_angles.py'),
        groom=digest(ROOT/'scripts/shaft_flow.py'),render=digest(ROOT/'scripts/render.py')),section


def channels(image,xy,d,w,height):
    from .raster import sample
    blur=lambda sigma:cv.GaussianBlur(image,(0,0),max(.54,sigma*height/4096.))
    base=blur(7.)
    signal=abs(blur(1.)-base)/(base+14.)*100.
    contrast=sample(cv.GaussianBlur(signal,(0,0),5.*height/4096.),xy)
    return assess(d,w,sample(blur(4.),xy),contrast)


def portrait(plate,section,rec):
    from .shaft_flow import score
    from .transport import LUMA
    x,y,r,h=rec['box']
    a,b,c,d=section['box']
    k=rec['size'][1]//1707
    crop=plate[b*k-y:d*k-y,a*k-x:c*k-x]
    estimate=cv.resize(crop,(c-a,d-b),interpolation=cv.INTER_AREA)[:,:,::-1].astype('f')@LUMA/65535.
    return score(section['photo'],estimate,section['w'],section['test'],section['px'])


def which(request,label):
    modes=list(request.get('labels',OPT['modes']))
    if not modes or modes[0]!='original' or len(set(modes))!=len(modes) or 'open' in modes:
        raise ValueError('Unknown or repeated hair settings')
    return modes.index(label)


def backend_match(device,request):
    if request not in (None,'CPU','HIP'):
        raise ValueError('Unknown requested Cycles backend')
    return device=='CPU' or (request=='HIP' and device=='GPU')


def shot(parent,info,section,label,stage,backend=None):
    from .runtime import blender
    hidden=label=='open'
    mode=0 if hidden else which(info['request'],label)
    recipe={k:info[k] for k in ('request','worker','render','groom')}
    recipe.update(label=label,index=mode,hide=hidden)
    folder=parent/(label+'-'+signature(None,recipe,[])[:12])
    path=folder/'setup.json'
    if not path.exists():
        write(path,recipe)
    if read(path)!=recipe:
        raise ValueError('Camera or geometry changed')
    if not (folder/'stored.json').exists():
        blender('Set haircut '+label,'probe_hair_angles',folder,'create',file=OUT/'digital_human.blend',
            log=folder/'create.log')
    asset=folder/'portrait.blend'
    record=read(folder/'stored.json')
    if record['sha']!=digest(asset) or record['input']!=digest(path):
        raise ValueError('Incorrect optical reference')
    plan=dict(cameras=info['cameras'],take=info['take'],source=record['sha'])
    if backend is not None:
        plan['backend']=backend
    outputs=folder/(stage+'-'+signature(None,plan,[])[:10])
    take=outputs/'test.json'
    if not take.exists():
        write(take,plan)
    if read(take)!=plan:
        raise ValueError('Wrong camera geometry')
    if not all((outputs/(k+'.json')).is_file() for k in plan['cameras']):
        blender('Hair profile '+label,'probe_hair_angles',folder,take,file=asset,log=outputs/'cycles.log')
    with np.load(CP/info['request']['file']) as z:
        sites=z['points'][0,:,0]
        w=z['w']*np.exp(-.5*((sites[:,1]-64.)/7.)**2)
        offset=z['d']
    scores={}
    frames={}
    for name,v in plan['cameras'].items():
        target=outputs/(name+'.png')
        header=read(target.with_suffix('.json'))
        if (not backend_match(header.get('device'),backend) or
            header!=dict(sha=digest(target),spec=digest(take),model=record['sha'],samples=info['take']['samples'],
                       seed=info['take']['seed'],device=header['device'],camera=v['pose']['eye'])):
            raise ValueError('Unmatched hair trial')
        img=cv.imread(str(target),cv.IMREAD_UNCHANGED)
        a,b,c,d=v['box']
        if img.dtype!=np.uint16 or img.shape!=(d-b,c-a,3):
            raise ValueError('Uncalibrated scalp patch')
        if name=='reference':
            scores[name]=portrait(img,section,v)
        else:
            pose=read(OUT/'renders'/(name+'.json'))
            positions=roots(sites,pose,v['size'])-[a,b]
            gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY).astype('f')/257.
            scores[name]=channels(gray,positions,offset,w,v['size'][1])
        frames[name]=header['sha']
    result=dict(model=asset.relative_to(ROOT),images=outputs.relative_to(ROOT),frames=frames,
              settings=digest(take),asset=record,metrics=scores)
    write(outputs/'scores.json',result)
    print(label,[round(scores[k]['reverse'],3) for k in ANGLES],
           [round(scores['reference'][k],5) for k in ['fit','held','texture']],flush=True)
    return result


def trial(stage='trial',modes=None):
    cv.setNumThreads(2)
    folder,request=design.chart()
    document,section=plans(folder,request,stage)
    available={}
    labels=list(OPT['modes'])+['open'] if modes is None else ['original',*modes]
    for key in labels:
        result=shot(folder,document,section,key,stage)
        available[key]=result
        reference=available['original']
        if result['asset']['curves']['anchors']!=reference['asset']['curves']['anchors']:
            raise ValueError('Moving roots during relighting')
        if key not in ('open','original'):
            result['approved']=admit(reference['metrics'],result['metrics'])
            print('Admitted',key,result['approved'],flush=True)
    report=dict(specification=document,measures=available,
             confirmed=[name for name,row in available.items() if row.get('approved')])
    write(PAGE/(stage+'.json'),report)
    return report


def study():
    initial=trial()
    winners=initial['confirmed']
    if not winners:
        print('All tuft edits rejected')
        return None
    repeated=trial('repeat',winners)
    def score(k):
        return sum(sum(t['measures'][k]['metrics'][a]['reverse'] for a in ANGLES) for t in (initial,repeated))
    final=min(repeated['confirmed'],key=score,default=None)
    write(PAGE/'verdict.json',dict(stage=digest(PAGE/'trial.json'),repeat=digest(PAGE/'repeat.json'),
                        approved=final))
    print('Profile verification',final)
    return final


if __name__=='__main__':
    study()
