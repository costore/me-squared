"""Paired Microsoft DAViD predictions on actual photographs and registered Cycles views."""
from pathlib import Path
import fcntl,os,re,shutil,subprocess
import cv2 as cv
import numpy as np
from .common import ROOT,CP,MODELS,read,write,digest
from .david_infer import coordinates
from .raster import sample

OPT=read(ROOT/'configs/david.json')
URL='https://facesyntheticspubwedata.z6.web.core.windows.net/iccv-2025/models/'
TOOLS=ROOT/'.tools'


def setup():
    base=TOOLS/'david'
    binary=base/'bin/python'
    lock=ROOT/'requirements-david.lock'
    TOOLS.mkdir(exist_ok=True)
    stamp=base/'.portrait-versions'
    with (TOOLS/'david.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        offline=['--offline'] if os.getenv('PORTRAIT_OFFLINE')=='1' else []
        if not binary.is_file():
            subprocess.run(['uv','venv','--python','3.11',*offline,base],check=True)
        if not stamp.is_file() or digest(stamp)!=digest(lock):
            subprocess.run(['uv','pip','install',*offline,'--python',binary,'--require-hashes','-r',lock],check=True)
            shutil.copyfile(lock,stamp)
    return binary


def weights(key,spec):
    from .bootstrap import fetch
    if key not in ('normal','depth','multi-task'):
        raise ValueError('Unknown DAViD worker')
    folder=MODELS/'david'
    folder.mkdir(exist_ok=True)
    target=folder/(key+'-model-vitl16_384.onnx')
    with (folder/(key+'.lock')).open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        fetch(target,spec['sha256'],URL+target.name)
    return target


def boxes(shape,center,width,scales):
    h,w=shape[:2]
    crops=[]
    for scale in scales:
        if not scale:
            crops.append((0,0,w,h))
        else:
            side=min(h,w,round(scale*width))
            x,y=np.clip(np.rint(np.array(center)-side*.5).astype(int),[0,0],[w-side,h-side])
            crops.append((int(x),int(y),int(x+side),int(y+side)))
    return crops


def inputs(folder,images,regions,mirrors):
    rows=[]
    sizes=set()
    for tag,image in images.items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+',tag) or image.ndim!=3 or image.shape[2]!=3:
            raise ValueError('Invalid source input')
        sizes.add(image.shape[:2])
        name=folder/(tag+'.png')
        if image.dtype!=np.uint8:
            if not np.issubdtype(image.dtype,np.floating) or not np.isfinite(image).all():
                raise ValueError('Expect sRGB float or uint8')
            image=np.rint(np.clip(image,0.,1.)*255).astype(np.uint8)
        if name.exists():
            if not np.array_equal(cv.imread(str(name),cv.IMREAD_COLOR)[:,:,::-1],image):
                raise ValueError('Geometry source image changed')
        else:
            tmp=name.with_suffix('.part.png')
            if not cv.imwrite(str(tmp),image[:,:,::-1]):
                raise ValueError('Cannot produce DAViD input')
            tmp.replace(name)
        sha=digest(name)
        for j,box in enumerate(regions):
            for flip in mirrors:
                label=f'{tag}_{j:02d}_{int(flip)}.npz'
                rows.append(dict(tag=tag,file=label,input=str(name),sha256=sha,level=j,box=list(box),mirror=flip))
    if len(sizes)!=1:
        raise ValueError('Paired views must be registered first')
    return rows


def samples(path,box,xy):
    with np.load(path) as a:
        keys=[key for key in a.files if key!='padding']
        start=a[keys[0]]
        points=coordinates(xy,box,a['padding'],start.shape[0])
        values={k:sample(a[k],points,cv.INTER_CUBIC) for k in keys}
        if 'normal' in values:
            n=values['normal']
            values['normal']=n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-8)
        if 'foreground' in values:
            values['foreground']=np.clip(values['foreground'],0.,1.)
        values['inside']=np.all((xy>=box[:2])&(xy<box[2:]),axis=-1)
        return values


def predict(view,images,root,opt=OPT):
    from .runtime import execute
    binary=setup()
    root.mkdir(exist_ok=True,parents=True)
    center=np.median(view['pts'][[1,6,197,168,4],:2],axis=0)
    regions=boxes(view['rgb'].shape,center,view['row']['face_width_px'],opt['scales'])
    rows=inputs(root,images,regions,opt['mirror'])
    packs={}
    for name,spec in opt['models'].items():
        folder=root/name
        folder.mkdir(exist_ok=True)
        plan=folder/'inference.json'
        done=plan.with_suffix('.done.json')
        args=dict(weights=str(MODELS/'david'/(name+'-model-vitl16_384.onnx')),digest=spec['sha256'],
                  threads=opt['threads'],fields=spec['fields'],items=rows,code=digest(ROOT/'scripts/david_infer.py'))
        if plan.is_file() and read(plan)!=args:
            raise ValueError('DAViD inference manifest changed')
        write(plan,args)
        def complete():
            if not done.exists():
                return False
            result=read(done)
            return result['plan']==digest(plan) and len(result['items'])==len(rows) and all(
                row['item']==expected and row['network']==spec['sha256'] and (folder/expected['file']).is_file()
                and row['output']==digest(folder/expected['file']) for row,expected in zip(result['items'],rows))
        if not complete():
            weights(name,spec)
            execute([binary,'-u','-m','scripts.david_infer',plan],folder/'inference.log','DAViD '+name)
        if not complete():
            raise ValueError('Incomplete DAViD prediction')
        packs[name]=read(done)
    return packs


def collect(packs,root,xy):
    out={}
    for name,meta in packs.items():
        for item in meta['items']:
            row=item['item']
            key=(name,row['level'],row['mirror'])
            data=samples(root/name/row['file'],row['box'],xy)
            out.setdefault(key,{})[row['tag']]=data
    return out
