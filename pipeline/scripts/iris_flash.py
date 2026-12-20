"""Measure camera-specific iris detail with physical macro flash heads and soft fill."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
import cv2 as cv
from .common import CP,ROOT,OUT,REPORT,read,write,digest
from . import front_reflection as front
from . import diffuser
from .journal import signature

OPT=read(ROOT/'configs/iris-flash.json')
WORK=CP/'rehearsal/iris-flash'
PAGE=REPORT/'studies/iris-flash'
KEY='Eye • lower softbox'
UPPER='Eye • reflected strip'


def compose(fields,weights):
    if not fields or set(fields)!=set(weights):
        raise ValueError('Unregistered lighting basis')
    y=np.zeros_like(next(iter(fields.values())),dtype='f')
    for k,v in fields.items():
        if v.shape!=y.shape or not np.isfinite(v).all() or not 0<=weights[k]<=8.:
            raise ValueError('Invalid exposure')
        y+=v*weights[k]
    return y


def registration(a,b):
    aspect=lambda row:row['resolution'][1]/row['resolution'][0]
    return (abs(aspect(a)-aspect(b))<.001 and abs(aspect(a)-.65)<.001
        and all(np.allclose(a[k],b[k],rtol=0.,atol=1.e-7) for k in ('lens_mm','position_m','camera_matrix')))


def appearance(eye,reference):
    fields=['median','near_black','cluster','peak','active']
    if any(not 0<=m[k]<=1.00001 for m in (eye,reference) for k in fields):
        raise ValueError('Invalid corneal response')
    target=np.array([reference['median'],reference['near_black'],.014,max(.52,reference['peak']),.065])
    residual=np.asarray([eye[k] for k in fields])-target
    return float(abs(residual)@np.array([14.,1.21,6.,.46,.83]))


def camera():
    info=read(OUT/'renders/eye.json')
    src=OUT/'digital_human.blend'
    if (info['version']!=OPT['target'] or info['request']['source']!=digest(src)
         or info['sha256']!=digest(OUT/'renders/eye.png') or info['resolution']!=[4096,2662]
         or info['eye']!='Portrait • eye' or info['transform']!='AgX'):
        raise ValueError('Unexpected source camera')
    return src,info


def setup():
    source,config=camera()
    names={'Studio%02d'%n:label for n,label in enumerate(front.OPT['lights'])}
    lights=list(names)+list(OPT['panels'])
    plan=dict(**OPT['meter'],blend=config['request']['source'],lamps=names,lights=lights,
        sources=lights+['Sweep','Room','Residual'],focus=OPT['focus'],tint=OPT['tint'],
        reference=config['sha256'],version=OPT['target'],panels=OPT['panels'],
        profile=diffuser.design(*OPT['calibration']),capture=digest(ROOT/'scripts/probe_iris_flash.py'),
        nodes=digest(ROOT/'scripts/diffuser_nodes.py'),worker=digest(ROOT/'scripts/probe_studio_energy.py'),
        ocIO=digest(ROOT/'scripts/probe_softbox.py'))
    folder=WORK/signature(None,plan,[])[:16]
    return source,config,plan,folder


def meter():
    from .runtime import blender
    source,config,plan,folder=setup()
    doc=folder/'request.json'
    if not doc.exists():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Unexpected lamp plan')
    if not (folder/'record.json').is_file():
        blender('Macro irradiance','probe_iris_flash',doc,file=source,log=folder/'measure.log')
    receipt=read(folder/'record.json')
    pose=read(folder/'camera.json')
    if (not registration(pose,config) or receipt['plan']!=digest(doc)
        or receipt['model']!=digest(folder/'breakdown.blend') or receipt['engine']!='CPU'
        or pose['focus_m']!=config['focus_m'] or pose['exposure']!=config['exposure']):
        raise ValueError('Exposure mismatch')
    return folder,plan,receipt,pose


def accept(row,old):
    g=OPT['guards']
    e=row['aperture']
    between=lambda key,value:g[key][0]<=value<=g[key][1]
    return bool(row['score']<=old*(1.-g['min_gain']) and row['skin']<=g['skin']
             and between('sclera',row['sclera']) and between('iris_med',e['median'])
             and between('iris_peak',e['peak']) and between('cluster',e['cluster'])
             and row['detail']>=g['detail'] and row['clip']<=g['max_clip']
             and row['tint']<=g['tint'] and row['iris_shape']>=g['shape']
             and e['near_black']<=g['black'] and e['active']<=g['active'])


def dials(changes,existing):
    if set(changes)-set(existing)-set(OPT['panels']) or any(not 0.<=q<=8. for q in changes.values()):
        raise ValueError('Unknown or excessive flash power')
    return {**{k:1. for k in existing},**changes}


def reference():
    from .analyze_photos import selected
    from .portraits import eye_score
    view=selected()[0]
    records=eye_score(view,view['rgb']/255.)[0]
    result=next(row for row in records if row['side']=='R')
    return dict(photo=view['row']['sha256'],region='R',**result['photo'])


def roi(camera,box):
    from .glare import area_from_pose
    w,h=camera['resolution']
    u,v,x,y=box
    iris=area_from_pose(camera)
    region=iris[v:y,u:x]
    if region.sum()!=iris.sum() or region.sum()<2700:
        raise ValueError('Obscured corneal crop')
    def rect(*bounds):
        m=np.zeros((y-v,x-u),dtype=bool)
        for b in bounds:
            i,j,r,s=np.rint(np.asarray(b)*w/4096.).astype(int)-[u,v,u,v]
            if not (0<=i<r<=x-u and 0<=j<s<=y-v):
                raise ValueError('Cropped brightness guards')
            m[j:s,i:r]=True
        return m
    sclera=rect((2447,1333,2592,1418),(1491,1367,1659,1422))
    skin=rect((1372,1016,2600,1110),(1410,1660,2674,1812))
    if (sclera&region).any() or (skin&region).any():
        raise ValueError('Overlap of measured tissues')
    return dict(iris=region,skin=skin,sclera=sclera)


def basis():
    from .portrait_meter import responses
    from .studio_energy import balance
    folder,plan,receipt,pose=meter()
    fields={}
    a,b,c,d=plan['crop']
    for key,sha in receipt['files'].items():
        path=folder/(key+'_0001.exr')
        if digest(path)!=sha:
            raise ValueError('Modified light pass')
        rgb=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        if rgb is None or rgb.shape!=(d-b,c-a,3) or rgb.dtype!=np.float32:
            raise ValueError('Not linear RGB')
        fields[plan['lamps'].get(key,key)]=np.ascontiguousarray(rgb[:,:,::-1])
    error=balance(fields.pop('Total'),list(fields.values()))
    areas=roi(pose,plan['crop'])
    diffuse=2.**pose['exposure']
    cards={k:cv.GaussianBlur(v,(0,0),1.3)*diffuse for k,v in fields.items()}
    shares={k:{m:list(np.median(t[mask],axis=0).astype(float)) for m,mask in areas.items()}
                    for k,t in cards.items()}
    meta=dict(inputs=digest(folder/'record.json'),plan=digest(folder/'request.json'),directory=folder.relative_to(ROOT),
        camera=pose,balance=error,median=shares,origin=reference())
    write(PAGE/'transport.json',meta)
    print('Calibration',error,'reference',meta['origin'],flush=True)
    return folder,cards,responses(folder)[0],areas,meta


SEARCH=read(ROOT/'configs/iris-selection.json')


def variants():
    from itertools import product
    for head,flash,vane,fill,i in product(OPT['anchors'],OPT['specular'],OPT['fill'],
                                            SEARCH['panel_powers'],range(len(SEARCH['low_key']))):
        for remaining in SEARCH['black']:
            for top in SEARCH['strip']:
                yield {KEY:remaining,head:flash,vane:fill,UPPER:top,
                    'Softbox':SEARCH['low_key'][i],'Kicker':SEARCH['rim'][i]}


def search(data,masks,lut,meta):
    from .eye_meter import readout
    rng=np.random.default_rng(SEARCH['seed'])
    names=list(data)
    support={}
    fields=[]
    px=0
    for key,n in SEARCH['support'].items():
        valid=np.flatnonzero(masks[key].ravel())
        keep=rng.choice(valid,n,replace=False)
        fields.append(np.stack([data[t].reshape(-1,3)[keep] for t in names],axis=-1))
        support[key]=slice(px,px+n)
        px+=n
    samples=np.concatenate(fields)
    def weights(preset):
        return [preset.get(k,float(k not in OPT['panels'])) for k in names]
    def predict(rows):
        return readout(samples,np.array([weights(x) for x in rows]),lut)
    base=predict([{}])[0]
    origin=meta['origin']
    proposals=list(variants())
    def metrics(h):
        light=h[:,support['iris']]
        mid,peak=np.percentile(light,[50,99.45],axis=1)
        active=(light>mid[:,None]+.085).mean(1)
        black=(light<.015).mean(1)
        hot=np.mean(light>.27,axis=1)
        tissue=h[:,support['skin']]
        skin=np.abs(tissue-base[None,support['skin']]).mean(1)
        sclera=np.median(h[:,support['sclera']],axis=1)
        cost=(14.*abs(mid-origin['median'])+1.21*abs(black-origin['near_black'])+
              .46*abs(peak-.52)+.83*abs(active-.065)+6.*abs(hot-.014)+2.1*skin+
              1.64*abs(sclera-.185)+6.*np.maximum(skin-.043,0.)+
              2.*np.maximum(.38-peak,0.)+2.*np.maximum(peak-.79,0.)+
              3.*np.maximum(active-.12,0.))
        return np.column_stack((cost,mid,peak,black,active,hot,sclera,skin))
    increment=SEARCH['chunk']
    rows=np.concatenate([metrics(predict(proposals[i:i+increment])) for i in range(0,len(proposals),increment)])
    if not np.isfinite(rows).all():
        raise ValueError('Nonfinite forecast')
    columns='cost median peak near_black active hot sclera skin'.split()
    choices=[]
    for i in np.argsort(rows[:,0]):
        current=proposals[i]
        pair=[k for k in OPT['anchors']+OPT['fill'] if k in current]
        if any(row['pair'][0]==pair[0] and row['pair'][1]==pair[1] for row in choices):
            continue
        info=dict(zip(columns,rows[i].tolist()))
        choices.append(dict(index=int(i),pair=pair,forecast=info,settings=current))
        if len(choices)>=SEARCH['finalists']:
            break
    prior=dict(zip(columns,metrics(base[None])[0].tolist()))
    return dict(reference=prior,choices=choices,support=SEARCH['support'],simulations=len(rows),
       score=np.percentile(rows[:,0],[0,25,50,75,100]).tolist()),rows


def screen():
    cv.setNumThreads(3)
    folder,fields,lut,masks,meta=basis()
    result,rows=search(fields,masks,lut,meta)
    data=folder/'candidates.npy'
    if not data.exists():
        temp=folder/'running.npy'
        np.save(temp,rows)
        temp.replace(data)
    if not np.allclose(np.load(data),rows,rtol=1.e-5,atol=1.e-8):
        raise ValueError('Search changed since calibration')
    result.update(configuration=SEARCH,settings=OPT,measurement=digest(PAGE/'transport.json'),
        candidates=digest(data),list=signature(None,list(variants()),[]))
    write(PAGE/'selection.json',result)
    print('Median forecast',result['reference'],'simulated',result['simulations'],flush=True)
    for row in result['choices']:
        print(row['pair'],*[round(x,4) for x in row['forecast'].values()],flush=True)
    return result


def arm(name,changes):
    from .runtime import blender
    src,camera,plan,parent=setup()
    recipe=dict(label=name,bank=plan,worker=digest(ROOT/'scripts/probe_ring_portrait.py'),
          levels=dials(changes,plan['lamps'].values()),spp=camera['samples'])
    folder=parent/'studio'/(name+'-'+signature(None,recipe,[])[:12])
    spec=folder/'spec.json'
    if not spec.exists():
        write(spec,recipe)
    if read(spec)!=recipe:
        raise ValueError('Altered light bank')
    ready=folder/'model.json'
    asset=folder/'digital_human_eye.blend'
    if not ready.exists():
        blender('Macro setup '+name,'probe_ring_portrait','prepare',spec,file=src,log=folder/'prepare.log')
    info=read(ready)
    pose=info['pose']
    lamps=pose['lamps']
    counts=read(parent/'record.json')['lamps']
    originals={label:counts[k]['power'] for k,label in plan['lamps'].items()}
    if (info['input']!=digest(spec) or info['model']!=digest(asset)
        or not registration(dict(pose,resolution=camera['resolution']),camera)
        or any(pose[k]!=camera[k] for k in ('exposure','gamma','lens_mm','focus_m','dof','version'))
        or set(lamps)!=set(recipe['levels'])
        or sorted(read(OUT/'edit.json')['packed'])!=pose['images']):
        raise ValueError('Mismatch in optical or packed image state')
    for k,d in lamps.items():
        basis=originals[k] if k in originals else plan['panels'][k][2]
        if abs(d['energy']-basis*recipe['levels'][k])>1.8e-6:
            raise ValueError('Energy or bulb changed')
    return folder,asset,info


def expose(name,changes,stage):
    from .runtime import blender
    from .pixel_audit import file
    directory,asset,info=arm(name,changes)
    settings=OPT[stage]
    plan=dict(capture=settings,source=info['model'],pose=info['pose'],worker=digest(ROOT/'scripts/probe_ring_portrait.py'))
    folder=directory/(stage+'-'+signature(None,plan,[])[:12])
    doc=folder/'capture.json'
    if not doc.exists():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Changed trial')
    log=folder/'log.json'
    target=folder/'eye.png'
    if not log.exists():
        blender('Macro '+stage+' '+name,'probe_ring_portrait','expose',doc,file=asset,log=folder/'shoot.log')
    a=read(log)
    if (a['receipt']!=digest(doc) or digest(target)!=a['image'] or a['seed']!=settings['seed']
        or a['device']!='CPU' or a['samples']!=settings['samples'] or not file(target)['ok']):
        raise ValueError('Corrupted or mismatched eye exposure')
    image=rgb16(target)
    masks=roi(dict(info['pose'],resolution=a['size']),settings['crop'])
    if image.shape[:2]!=masks['iris'].shape:
        raise ValueError('Shifted study crop')
    note=dict(model=asset.relative_to(ROOT),source=info['model'],image=target.relative_to(ROOT),
        sha=digest(target),levels=changes,log=digest(log))
    return image,masks,note


def rgb16(path):
    raw=cv.imread(str(path),-1)
    if raw is None or raw.ndim!=3 or raw.dtype!=np.uint16 or raw.shape[2]!=3:
        raise ValueError('RGB16 render required')
    return raw[:,:,::-1].astype('f')/65535.


def detail(y,iris,w):
    # Bandpass at the same angular scale. Suppress all direct reflections and
    # lid boundaries before computing the robust texture contrast.
    scale=w/4096.
    g=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*round(scale*16)+1,)*2)
    inside=cv.erode((iris&(y<.145)).astype('u1'),g)>0
    if inside.sum()<500 or y.shape!=iris.shape or not np.isfinite(y).all():
        raise ValueError('Insufficient uncovered iris')
    def low(s):
        return cv.GaussianBlur(y,(0,0),s*scale)
    return float(np.percentile(np.abs(low(1.8)-low(8.0))[inside],70))


def best(pilot,held):
    if not set(held)<=set(pilot):
        raise ValueError('No corresponding screening test')
    valid=[k for k in held if held[k]['approved'] and pilot[k]['approved']]
    return min(valid,key=lambda k:.63*held[k]['score']+.37*pilot[k]['score'],default=None)


def measure(a,b,parts,reference,width):
    from .eye_source import quality
    iris=parts['iris']
    y0,y=[cv.transform(c,np.array([[.27,.64,.09]],'f')) for c in (a,b)]
    evidence=quality(b,iris)
    shape=evidence['minor_major']
    q=evidence['eye']
    chroma=lambda c:np.mean(c[parts['skin']],axis=0)
    tone=lambda c:c/max(1.e-6,float(np.sum(c)))
    tint=float(np.linalg.norm(tone(chroma(a))-tone(chroma(b))))
    skin=float(255*np.mean(np.abs(b[parts['skin']]-a[parts['skin']])))
    sclera=float(np.median(y[parts['sclera']]))
    lift=detail(y,iris,width)/max(.0001,detail(y0,iris,width))
    clip=float(np.mean(y[iris]>.965))
    score=(appearance(q,reference)+.11*abs(shape-.85)+.009*skin+1.6*abs(sclera-.185)
           +.16*max(0.,1.-lift)+9.*tint+8.*clip)
    return dict(aperture=q,iris_shape=shape,skin=skin,sclera=sclera,tint=tint,clip=clip,detail=lift,
             score=score,highlight=evidence['fraction'])


def capture(series,stage,origin):
    base,masks,base_record=expose('base',{},stage)
    width=OPT[stage]['width']
    meter=measure(base,base,masks,origin,width)
    rows={}
    for name,levels in series.items():
        alt,area,rec=expose(name,levels,stage)
        if any(not np.array_equal(area[k],v) for k,v in masks.items()):
            raise ValueError('Different camera projection')
        check=measure(base,alt,masks,origin,width)
        rows[name]=dict(**check,receipt=rec,approved=accept(check,meter['score']))
        write((ROOT/rec['image']).with_name('score.json'),dict(control=base_record,baseline=meter,
                    reference=origin,result=rows[name],rules=OPT['guards']))
        print(stage,name,round(check['score'],5),check['aperture']['median'],check['iris_shape'],
                    check['skin'],check['detail'],rows[name]['approved'],flush=True)
    result=dict(measures=rows,baseline=meter,control=base_record,source=origin,options=OPT)
    write(PAGE/(stage+'.json'),result)
    return result


def review():
    cv.setNumThreads(3)
    selection=read(PAGE/'selection.json')
    if (selection['settings']!=OPT or selection['measurement']!=digest(PAGE/'transport.json')
              or selection['configuration']!=SEARCH or selection['list']!=signature(None,list(variants()),[])):
        raise ValueError('Optical screen changed')
    origin=reference()
    series={'set_%05d'%u['index']:u['settings'] for u in selection['choices']}
    pilot=capture(series,'pilot',origin)
    q=pilot['measures']
    approved=[k for k in q if q[k]['approved']]
    qualified=sorted(approved,key=lambda k:q[k]['score'])[:SEARCH['holdout']]
    checks=capture({k:series[k] for k in qualified},'held',origin) if qualified else dict(measures={})
    chosen=best(q,checks['measures'])
    result=dict(source=digest(PAGE/'selection.json'),screen=digest(PAGE/'pilot.json'),
       confirmation=digest(PAGE/'held.json') if qualified else None,chosen=chosen,
       candidates=qualified,selection=series.get(chosen))
    print('Confirmed',chosen,flush=True)
    write(PAGE/'confirmed.json',result)
    return result
