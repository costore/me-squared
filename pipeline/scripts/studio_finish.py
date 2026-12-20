"""Real secondary and primary area-light falloff. The head and materials stay fixed."""
from . import front_reflection as front
import numpy as np
import cv2 as cv
from .common import ROOT,CP,OUT,REPORT,read,write,digest

OPT=read(ROOT/'configs/studio-finish.json')
LAB=front.WORK/'bilateral'
PAGE=front.INDEX
G=OPT['acceptance']


def passes(q):
    return bool(all(np.isfinite(q[k]) for k in ('jump','slope','glint_ratio','mean','iris','core'))
            and 0<=q['jump']<=G['jump'] and 0<=q['slope']<=G['slope']
            and G['peak'][0]<=q['glint_ratio']<=G['peak'][1]
            and 0<=q['mean']<=G['mean'] and 0<=q['iris']<=G['iris'])


def winner(entries):
    scores={}
    for k,points in entries.items():
        if set(points)!=set(OPT['views']):
            raise ValueError('Both registered cameras required')
        if all(passes(v) for v in points.values()):
            costs=[.39*v['jump']+.46*v['slope']+.1*v['mean']/G['mean']
                  +.05*v['iris']/G['iris'] for v in points.values()]
            scores[k]=.55*max(costs)+.45*np.mean(costs)
    return min(scores,key=scores.get,default=None)


def specularity(image,mask):
    if image.shape!=mask.shape or mask.dtype!=bool or mask.sum()<80 or not np.isfinite(image).all():
        raise ValueError('No registered reflection')
    selected=cv.GaussianBlur(image.astype('f'),(0,0),.9)[mask]
    return float(np.quantile(selected,.998)-np.quantile(selected,.20))


def evaluate(view,reference,start,finish):
    params=OPT['views'][view]
    u,v,w,h=params['crop']
    needed=(h-v,w-u)
    if (reference.shape!=needed or start.shape!=needed or finish.shape!=needed):
        raise ValueError('Different lenses or resolution')
    boundary=params['line'].copy()
    for key in ('a','b'):
        boundary[key]=(np.asarray(boundary[key])-[u,v]).tolist()
    def mask(key):
        x,y,i,j=params[key]
        if not (u<=x<i<=w and v<=y<j<=h):
            raise ValueError('Changed lens projection')
        region=np.zeros(needed,bool)
        region[y-v:j-v,x-u:i-u]=True
        return region
    iris=mask('iris')
    outside=~(mask('halo')|iris)
    start_edge=front.gradient(reference,start,boundary)
    end_edge=front.gradient(reference,finish,boundary)
    light=specularity(start,mask('glint'))
    if start_edge['step']<4. or start_edge['strength']<1. or light<30.:
        raise ValueError('Insufficient subject contrast '+str((start_edge['step'],start_edge['strength'],light)))
    diff=np.abs(finish-start)
    result=dict(jump=end_edge['step']/start_edge['step'],slope=end_edge['strength']/start_edge['strength'],
        before=start_edge['step'],after=end_edge['step'],peak_before=light,
        glint_ratio=specularity(finish,mask('glint'))/light,mean=float(diff[outside].mean()),
        iris=float(diff[iris].mean()),core=end_edge['core'])
    result['accepted']=passes(result)
    return result


def try_lamps(label,lights,bare=False,factors=None):
    from .journal import signature
    from .runtime import blender
    source=OUT/'digital_human.blend'
    edit=read(OUT/'edit.json')
    if edit['sha']!=digest(source) or edit['version']!=OPT['source']:
        raise ValueError('Different edit')
    for view in OPT['views']:
        plate=read(OUT/'renders'/(view+'.json'))
        if (plate['request']['source']!=edit['sha'] or plate['resolution']!=OPT['resolution']
                or plate['sha256']!=digest(OUT/'renders'/(view+'.png'))):
            raise ValueError('Changed starting camera')
    def sha(key):
        return digest(ROOT/'scripts'/(key+'.py'))
    plan=dict(version=OPT['source'],source=edit['sha'],images=edit['packed'],
            seed=OPT['seed'],samples=OPT['spp'],film=OPT['resolution'],bare=bare,
            boxes={k:spec['crop'] for k,spec in OPT['views'].items()},adjust=lights,
            lights=front.OPT['lights'],worker=sha('probe_studio_finish'),nodes=sha('diffuser_nodes'),
            shot=sha('render'),plates=sha('plates'))
    if factors:
        if set(factors)!=set(lights) or any(not .8<=x<=1.35 for x in factors.values()):
            raise ValueError('Unbounded lamp flux')
        plan.update(factors=factors,calibration=sha('probe_studio_flux'))
    folder=LAB/(label+'-'+signature(None,plan,[])[:16])
    doc=folder/'plan.json'
    if not doc.exists():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Stored design changed')
    asset=folder/'digital_human_studio.blend'
    receipt=folder/'receipt.json'
    if not receipt.exists():
        worker='probe_studio_flux' if factors else 'probe_studio_finish'
        blender('Set studio '+label,worker,doc,'save',file=source,log=folder/'save.log')
    rec=read(receipt)
    if rec['input']!=digest(doc) or rec['model']!=digest(asset):
        raise ValueError('Stored photo studio changed')
    if not all((folder/(v+'.json')).is_file() for v in plan['boxes']):
        blender('Prove studio '+label,'probe_studio_finish',doc,'shoot',file=asset,log=folder/'shoot.log')
    exposures={}
    for v,(a,b,c,d) in plan['boxes'].items():
        info=read(folder/(v+'.json'))
        path=folder/(v+'.png')
        if info!=dict(model=rec['model'],device='CPU',camera='Portrait • '+v,
                samples=OPT['spp'],seed=OPT['seed'],bare=bare,bounds=[a,b,c,d],sha=digest(path)):
            raise ValueError('Changed meter '+v)
        exposures[v]=front.luma(path,(d-b,c-a))
    return dict(**rec,folder=folder.relative_to(ROOT),plan=plan),exposures


def selection():
    from .diffuser import OPT as calibration, design
    repeated=read(PAGE/'repeat.json')
    if (not repeated['passes'] or repeated['emitter']!=OPT['lower']
            or repeated['parent']!=digest(PAGE/'selection.json')):
        raise ValueError('First reflection not confirmed')
    records={}
    records['control'],base=try_lamps('control',{})
    records['guide'],guide=try_lamps('guide',{},True)
    tests={}
    for i in OPT['candidates']:
        k='upper_'+str(i)
        config={OPT['lower']:repeated['diffuser'],OPT['upper']:design(*calibration['bench']['lamps'][i-1])}
        records[k],images=try_lamps(k,config)
        if any(v['state']!=records['control']['state'] for v in records.values()):
            raise ValueError('Camera, world or power changed')
        tests[k]={view:evaluate(view,guide[view],base[view],images[view]) for view in OPT['views']}
        write(ROOT/records[k]['folder']/'score.json',dict(control=records['control']['model'],
            bare=records['guide']['model'],test=records[k]['model'],metrics=tests[k]))
        print(k,tests[k],flush=True)
    best=winner(tests)
    result=dict(cases=records,metrics=tests,selection=best,basis=digest(PAGE/'repeat.json'),settings=OPT)
    write(PAGE/'pair.json',result)
    print('Two-camera selection',best,flush=True)
    return result


def triplets(origin,first,second,required):
    """Compare the two studio records against the same transformed source detections."""
    keys=sorted(origin.keys()&first.keys()&second.keys())
    if not keys or len(keys)<required:
        raise ValueError('Insufficient common detections')
    a,b=np.array([[origin[k]@j[k] for k in keys] for j in (first,second)])
    shift=b-a
    if not np.isfinite(shift).all() or abs(np.array([a,b])).max()>1.00001:
        raise ValueError('Unexpected face descriptor')
    return dict(count=len(keys),ids=keys,mean=float(shift.mean()),base=float(a.mean()),new=float(b.mean()),
        deltas=shift.tolist(),median=float(np.median(shift)),spread=float(shift.std()))


def checked(q):
    return bool(q['overlap'] and passes(q['crop']) and q['full']['mae']<=G['global_mae']
          and q['full']['q99']<=G['global_p99'] and q['identity']['mean']>=-G['mean_maximum_drop'])


def develop(pair='pair.json'):
    from .production_batches import plate
    from .journal import signature
    doc=read(PAGE/pair)
    chosen=doc['selection']
    if doc['settings']!=OPT or doc['basis']!=digest(PAGE/'repeat.json') or winner(doc['metrics'])!=chosen:
        raise ValueError('Changed camera selection')
    if chosen is None:
        raise ValueError('No two-view candidate qualified')
    rec=doc['cases'][chosen]
    src=ROOT/rec['folder']/'digital_human_studio.blend'
    if digest(src)!=rec['model'] or digest(OUT/'digital_human.blend')!=rec['plan']['source']:
        raise ValueError('Changed model')
    configs=[read(OUT/'renders'/(view+'.json'))['request'] for view in OPT['views']]
    root=LAB/'prints'/signature(rec['model'],configs,[])[:16]
    for cfg in configs:
        if cfg['source']!=rec['plan']['source'] or cfg['long_edge']!=OPT['resolution'][1]:
            raise ValueError('Changed original 4K')
        plate(src,cfg['view'],cfg['long_edge'],cfg['samples'],cfg['maximum'],cfg['margin'],
            storage=root/'tiles',out=root/'renders')
    return src,root


def verify_camera(view,root,src,origin,model,rec):
    from . import region_pairs, stability
    base=OUT/'renders'
    def capture(path,source):
        d=read(path.with_suffix('.json'))
        if (d['sha256']!=digest(path) or d['request']['source']!=source
             or d['version']!=OPT['source'] or d['resolution']!=OPT['resolution']):
            raise ValueError('Wrong native plate')
        frame=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        if frame is None or frame.dtype!=np.uint16 or frame.shape!=(*OPT['resolution'][::-1],3):
            raise ValueError('Different RGB encoding')
        return d,frame
    original=digest(OUT/'digital_human.blend')
    a,prev=capture(base/(view+'.png'),original)
    b,next_frame=capture(root/'renders'/(view+'.png'),digest(src))
    g,guide=capture(base/('bare_'+view+'.png'),original)
    parameters=['eye','lens_mm','camera_matrix','focus_m','scene','position_m','dof','threshold',
          'exposure','gamma','transform']
    if any(a[k]!=b[k] or a[k]!=g[k] for k in parameters) or any(a[k]!=b[k] for k in ('samples','seed')):
        raise ValueError('Different camera, exposure, focus or sample budget')
    def patch(frame):
        x,y,r,t=OPT['views'][view]['crop']
        return (frame[y:t,x:r]@np.array([.0722,.7152,.2126]))/257.
    local=evaluate(view,patch(guide),patch(prev),patch(next_frame))
    del guide
    diff=cv.absdiff(next_frame,prev)
    whole=dict(mae=float(diff.mean()/257.),q99=float(np.quantile(diff,.99)/257.))
    del diff
    def descriptor(frame):
        small=cv.resize(frame,(1024,1280),interpolation=cv.INTER_AREA)
        image=cv.cvtColor(cv.convertScaleAbs(small,alpha=1./257.),cv.COLOR_BGR2RGB)
        return stability.observe(image,model,rec,stability.OPT)
    q,r=descriptor(prev),descriptor(next_frame)
    identity=triplets(origin[1],q[1],r[1],stability.OPT['minimum'])
    paired,_=stability.paired(q,r,stability.OPT)
    identity['between_renders_px']=paired['consensus']
    del prev,next_frame
    regions=region_pairs.camera(view,root/'tiles',root/'renders')
    write(root/(view+'-pairs.json'),regions)
    report=dict(start=a['sha256'],finish=b['sha256'],bare=g['sha256'],samples=b['samples'],
            camera=a['camera_matrix'],crop=local,full=whole,identity=identity,overlap=regions['passed'])
    report['accepted']=checked(report)
    print(view,local,whole,identity['mean'],report['accepted'],flush=True)
    return report


def verify(pair='pair.json'):
    import shutil
    from .analyze_photos import detector,selected
    from . import stability
    from .common import MODELS
    src,root=develop(pair)
    photo=selected()[0]
    cv.setNumThreads(3)
    sf=MODELS/'face_recognition_sface_2021dec.onnx'
    rec=cv.FaceRecognizerSF.create(str(sf),'')
    results={}
    with detector() as model:
        origin=stability.observe(photo['rgb'],model,rec,stability.OPT)
        for view in OPT['views']:
            results[view]=verify_camera(view,root,src,origin,model,rec)
    approved=all(row['accepted'] for row in results.values())
    record=dict(asset=src.relative_to(ROOT),root=root.relative_to(ROOT),source=digest(src),views=results,
       photo=photo['row']['sha256'],network=digest(sf),probe=stability.OPT,parent=digest(PAGE/pair),selection=pair,
       passed=approved)
    write(root/'proof.json',record)
    write(PAGE/'proof.json',record)
    if approved:
        option=OUT/'options/studio'
        for path in [src]+[root/'renders'/(v+ext) for v in OPT['views'] for ext in ('.png','.json')]:
            target=option/path.relative_to(root) if path.is_relative_to(root) else option/path.name
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and digest(target)!=digest(path):
                raise ValueError('Preserve earlier studio in '+str(target.parent))
            if not target.exists():
                temp=target.with_name(target.name+'.incoming')
                shutil.copyfile(path,temp)
                if digest(temp)!=digest(path):
                    raise ValueError('Copy mismatch')
                temp.replace(target)
    return record
