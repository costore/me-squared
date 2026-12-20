"""A separately trained detector, landmark estimator and ResNet. No embeddings leave memory."""
from pathlib import Path
import cv2 as cv
import numpy as np
from .common import ROOT,CP,OUT,REPORT,write,read,digest
from . import independent_weights as weights

OPT=read(ROOT/'configs/independent-identity.json')
GRID=read(ROOT/OPT['scale'])
OUTPUT=ROOT/OPT['study']
BASE=OPT['defining']
VERSION=OPT['version']
QUERY=CP/'feedback/cross_scale.json'


def warp(image,p):
    from .stability import transform
    size=image.shape[1::-1]
    affine=transform(size,p)
    return cv.warpAffine(image,affine,size,flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101),affine


def record(reference,vectors,motion,index):
    v=np.asarray(vectors,float)
    ref=np.asarray(reference,float)
    if (ref.shape!=(128,) or v.shape!=(4,128) or not np.isfinite(v).all()
             or not np.isfinite(ref).all() or not np.isfinite(motion) or motion<0):
        raise ValueError('Invalid feature set')
    raw,photo,fixed,anchor=np.linalg.norm(v-ref[None,:],axis=1)
    return dict(id=index,self=float(raw),photo_crop=float(photo),fixed_crop=float(fixed),
               anchor_only=float(anchor),anchor_shift=float(motion))


def effects(parent,current):
    # Additive split, averaging both possible orders for pixel and crop changes.
    bb,ab,ba,aa=current['self'],current['anchor_only'],current['fixed_crop'],parent
    if not all(np.isfinite(x) and x>=0. for x in (aa,ba,ab,bb)):
        raise ValueError('Missing distances')
    return dict(appearance=.5*((ba-aa)+(bb-ab)),alignment=.5*((ab-aa)+(bb-ba)),total=bb-aa)


def describe(v):
    x=np.asarray(v,'d')
    if x.ndim!=1 or not x.size or not np.isfinite(x).all():
        raise ValueError('Require finite measurements')
    return dict(median=float(np.median(x)),q10=float(np.percentile(x,10.)),
               q90=float(np.percentile(x,90.)),mean=float(x.mean()))


def paired(before,after,minimum=GRID['minimum']):
    a,b=[{r['id']:r for r in g} for g in [before,after]]
    ids=sorted(set(a)&set(b))
    if len(ids)<minimum or len(a)!=len(before) or len(b)!=len(after):
        raise ValueError('Invalid or insufficient paired detections')
    values=[effects(a[i]['self'],b[i]) for i in ids]
    result={k:describe([r[k] for r in values]) for k in values[0]}
    return dict(ids=ids,better=sum(1 for r in values if r['total']<0.),
            shared_change=describe([b[i]['photo_crop']-a[i]['photo_crop'] for i in ids]),**result)


def locate(rgb,detector,shape):
    h,w=rgb.shape[:2]
    import dlib
    for side in OPT['sizes']:
        scale=side/max(w,h)
        resized=cv.resize(rgb,(round(w*scale),round(h*scale)),interpolation=cv.INTER_AREA)
        found=detector(resized,0)
        if len(found)!=1:
            continue
        face=found[0]
        box=dlib.rectangle(round(face.left()*w/resized.shape[1]),round(face.top()*h/resized.shape[0]),
                           round(face.right()*w/resized.shape[1]),round(face.bottom()*h/resized.shape[0]))
        prediction=shape(rgb,box)
        if prediction.num_parts!=5:
            raise ValueError('Expected five independent landmarks')
        return prediction,side
    return None,None


def points(prediction):
    return np.array([[p.x,p.y] for p in prediction.parts()],float)


def run_pair(rgb,previous,photo,probe_id,recognizer,detector,shape):
    import dlib
    images=[warp(im,GRID['probes'][probe_id])[0] for im in [photo,previous,rgb]]
    anchors=[locate(im,detector,shape) for im in images]
    if any(p is None for p,z in anchors):
        return None
    codes=[(0,0),(2,2),(2,0),(2,1),(1,2),(1,1)]
    chips=[dlib.get_face_chip(images[i],anchors[j][0],size=OPT['chip'],padding=OPT['pad'])
           for i,j in codes]
    vectors=np.asarray(recognizer.compute_face_descriptor(chips,0))
    displacement=np.linalg.norm(points(anchors[2][0])-points(anchors[1][0]),axis=1)
    photo_error=np.linalg.norm(points(anchors[2][0])-points(anchors[0][0]),axis=1)
    item=record(vectors[0],vectors[1:5],displacement.mean(),probe_id)
    item.update(parent=float(np.linalg.norm(vectors[5]-vectors[0])),
                 mean_five=float(photo_error.mean()),sizes=[side for p,side in anchors])
    return item


def load_models():
    import dlib
    if dlib.__version__!=VERSION:
        raise ValueError('Expected dlib '+VERSION)
    network,landmark=weights.prepare(download=False)
    return dlib.face_recognition_model_v1(str(network)),dlib.get_frontal_face_detector(),dlib.shape_predictor(str(landmark))


def image(file,size=None):
    rgb=cv.imread(str(file),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
    if rgb is None:
        raise ValueError('Missing photo')
    if size and rgb.shape[1::-1]!=size:
        if rgb.shape[0]<size[1] or abs(rgb.shape[0]/size[1]-rgb.shape[1]/size[0])>.002:
            raise ValueError('Unexpected frame size')
        rgb=cv.resize(rgb,size,interpolation=cv.INTER_AREA)
    return cv.cvtColor(rgb,cv.COLOR_BGR2RGB)

def sources():
    rank=read(QUERY)
    if (rank['best']!=BASE or rank['pairs']!=len(GRID['probes'])
            or OPT['scope']!='post_selection_only' or BASE not in rank['relative']):
        raise ValueError('Assessment needs the selected paired portrait')
    photos=read(REPORT/'photos.json')
    chosen=photos['selected']
    original=ROOT/chosen[0]
    if (len(chosen)!=1 or digest(original)!=next(i['sha256'] for i in photos['photos'] if i['file']==chosen[0])):
        raise ValueError('Expected the original project photo')
    hardware=read(REPORT/'studies/mount/hardware-replay.json')
    branch=ROOT/read(ROOT/'configs/hardware-review.json')['branch']/'checkpoints'
    if hardware['base']!=BASE or digest(original)!=hardware['photo']:
        raise ValueError('Different photo in accessory archive')
    saved={k:v for step in read(CP/'stages.json').values() if step.get('status')=='complete'
            for k,v in step.get('products',{}).items()}
    plan={}
    for grid in ['native','plate']:
        files={}
        stages=[BASE]+[k for k in rank['relative'] if k!=BASE]+OPT['posterior']
        if grid=='native':
            stages+=OPT['milestones']
        for k in stages:
            alternative=k in OPT['posterior']
            if grid=='native':
                asset=(branch if alternative else CP)/'feedback'/k
                loc=asset/'matched.png'
                result=asset/'metrics.json'
                if not alternative and any(digest(file)!=saved[str(file.relative_to(ROOT))]['sha256']
                         for file in (loc,result,asset/'portrait.blend')):
                    raise ValueError('Different native geometry '+k)
            else:
                asset=(branch/'rehearsal/response' if alternative else CP/'40_full_scale')/k
                loc=asset/'renders/reference.png'
                result=asset/'metrics.json'
                proof=hardware['scenes'][k]['image'] if alternative else rank['evidence']['images'][k]
                if proof!=digest(loc) or proof!=read(loc.with_suffix('.json'))['sha256']:
                    raise ValueError('Wrong camera exposure')
            if k in files or not loc.is_file():
                raise ValueError('Missing shot')
            files[k]=dict(image=str(loc.relative_to(ROOT)),sha=digest(loc),metric=digest(result),
                           sface=read(result)['identity_cosine'])
        plan[grid]=files
    return original,plan


def summarize(rows):
    ok=sorted(rows,key=lambda entry:entry['id'])
    if (len({v['id'] for v in ok})!=len(ok) or len(ok)<GRID['minimum']
                or any(v['id']<0 or v['id']>=len(GRID['probes']) for v in ok)):
        raise ValueError('Insufficient paired views')
    stats={k:describe([x[k] for x in ok]) for k in
               ('self','photo_crop','fixed_crop','anchor_only','anchor_shift','mean_five')}
    return dict(n=len(ok),first=next((v['self'] for v in ok if v['id']==0),None),**stats)


def context():
    import dlib
    from .journal import signature
    files=[Path(__file__),ROOT/'scripts/independent_weights.py',ROOT/'scripts/stability.py',
           ROOT/'requirements-check.lock']
    setup=dict(dlib=dlib.__version__,cuda=dlib.DLIB_USE_CUDA,avx=dlib.USE_AVX_INSTRUCTIONS,
        numpy=np.__version__,opencv=cv.__version__,weights=weights.WEIGHTS,assessment=OPT,grid=GRID)
    return setup,signature(None,setup,files)


def run_one(key,photo,files,grid,profile):
    from .journal import signature
    plan=dict(protocol=profile,photo=digest(photo),base=files[BASE],view=files[key],scale=grid,label=key)
    stamp=signature(None,plan,[])
    folder=CP/'rehearsal/independent'/grid/key/stamp[:16]
    item=folder/'measurement.json'
    if item.exists():
        old=read(item)
        if old['inputs']!=plan or summarize(old['rows'])!=old['summary']:
            raise ValueError('Corrupt descriptor audit')
        return item
    if not hasattr(run_one,'devices'):
        cv.setNumThreads(1)
        run_one.devices=load_models()
    rgb=image(photo)
    if rgb.shape!=(1707,1280,3):
        raise ValueError('Require the archived orientation and dimensions')
    size=rgb.shape[1::-1]
    other=image(ROOT/files[key]['image'],size)
    initial=image(ROOT/files[BASE]['image'],size)
    rows=[]
    for i in range(len(GRID['probes'])):
        file=folder/f'p{i:02d}.json'
        if not file.exists():
            sample=run_pair(other,initial,rgb,i,*run_one.devices)
            write(file,dict(stamp=stamp,observation=sample))
        entry=read(file)
        if entry['stamp']!=stamp:
            raise ValueError('Different geometry or detector')
        data=entry['observation']
        if data is not None:
            if data['id']!=i:
                raise ValueError('Probe order')
            rows.append(data)
    check=summarize(rows)
    if key==BASE and any(x['anchor_shift']>0. or abs(x['self']-x['parent'])>1.e-6 for x in rows):
        raise ValueError('Self-control failed')
    write(item,dict(inputs=plan,rows=rows,summary=check))
    print('Checked',grid,key,check['n'],round(check['self']['median'],6),round(check['photo_crop']['median'],6),flush=True)
    return item


def inspect():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    photo,inputs=sources()
    profile,stamp=context()
    with ProcessPoolExecutor(max_workers=OPT['workers'],mp_context=mp.get_context('spawn')) as pool:
        pending={(g,k):pool.submit(run_one,k,photo,v,g,stamp)
                 for g,v in inputs.items() for k in v}
        output={}
        for grid,table in inputs.items():
            results={}
            base=None
            for k in table:
                file=pending[(grid,k)].result()
                doc=read(file)
                if k==BASE:
                    base=doc['rows']
                control={x['id']:x['self'] for x in base}
                if any(abs(v['parent']-control[v['id']])>1.e-6 for v in doc['rows']):
                    raise ValueError('The paired control changed')
                results[k]=dict(path=str(file.relative_to(ROOT)),digest=digest(file),source=table[k],
                           summary=doc['summary'],difference=paired(base,doc['rows']))
            output[grid]=results
    write(OUTPUT/'study.json',dict(versions=profile,protocol=stamp,reference=digest(photo),
         selection=digest(QUERY),original=str(photo.relative_to(ROOT)),data=output))


if __name__=='__main__':
    inspect()
