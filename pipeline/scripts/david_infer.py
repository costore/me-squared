"""Local, single-session DAViD inference. Raw network scales have no metric units."""
import sys,time
from pathlib import Path
import cv2 as cv
import numpy as np
from .common import read,write,digest


def prepare(bgr,box,mirror,size=512):
    x,y,x1,y1=map(int,box)
    h,w=bgr.shape[:2]
    if bgr.ndim!=3 or bgr.shape[2]!=3 or not (0<=x<x1<=w and 0<=y<y1<=h):
        raise ValueError('Invalid BGR input or crop')
    crop=bgr[y:y1,x:x1]
    if crop.dtype in (np.uint8,np.uint16):
        crop=crop.astype('f')/np.iinfo(crop.dtype).max
    elif np.issubdtype(crop.dtype,np.floating) and np.isfinite(crop).all():
        crop=np.clip(crop.astype('f'),0.,1.)
    else:
        raise ValueError('Unusable input')
    height,width=crop.shape[:2]
    edge=max(height,width)
    l,t=(edge-width)//2,(edge-height)//2
    square=cv.copyMakeBorder(crop,t,edge-height-t,l,edge-width-l,cv.BORDER_REPLICATE)
    while len(square)>3*size:
        square=cv.pyrDown(square)
    scaled=cv.resize(square,(size,size),interpolation=cv.INTER_LINEAR)
    if mirror:
        scaled=scaled[:,::-1]
    return np.ascontiguousarray(scaled.transpose(2,0,1)[None]),(l,t,width,height,edge)


def coordinates(xy,box,pad,size=512):
    """Use the exact pixel centres of pyrDown followed by half-pixel linear resize."""
    side=pad[-1]
    p=np.asarray(xy)-np.asarray(box[:2])+pad[:2]
    while side>3*size:
        side=(side+1)//2
        p=p*.5
    return (p+.5)*(size/side)-.5


def unpack(outputs,mirror):
    fields={}
    if len(outputs) not in (1,3):
        raise ValueError('Unknown output count')
    shape=None
    for out in outputs:
        if out.ndim not in (3,4) or out.shape[0]!=1 or not np.all(np.isfinite(out)):
            raise ValueError('Invalid output tensor')
        if shape is None:
            shape=out.shape[-2:]
        if out.shape[-2:]!=shape or shape[0]!=shape[1]:
            raise ValueError('Inconsistent output size')
        if out.ndim==3:
            k,v='depth',out[0]
        elif out.shape[1]==3:
            k='normal'
            v=out[0].transpose(1,2,0)
            v=v/np.maximum(1.e-8,np.linalg.norm(v,axis=2,keepdims=True))
            if mirror:
                v[:,:,0]*=-1.
        elif out.shape[1]==1:
            k='foreground' if len(outputs)>1 else 'depth'
            v=out[0,0].clip(0.,1.) if k=='foreground' else out[0,0]
        else:
            raise ValueError('Unexpected number of channels')
        if k in fields:
            raise ValueError('Duplicate output type')
        fields[k]=np.ascontiguousarray(v[:,::-1] if mirror else v,dtype='f')
    return fields


def worker(plan):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    cv.setNumThreads(1)
    root=plan.parent
    job=read(plan)
    weights=Path(job['weights'])
    if job['digest']!=digest(weights):
        raise ValueError('Invalid DAViD weights')
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=job['threads']
    opt.inter_op_num_threads=1
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess=ort.InferenceSession(str(weights),sess_options=opt,providers=['CPUExecutionProvider'])
    tensor=sess.get_inputs()[0]
    if tensor.shape[-3:]!=[3,512,512]:
        raise ValueError('Unexpected DAViD network signature')
    records=[]
    last=None
    for i,row in enumerate(job['items']):
        path=root/row['file']
        side=path.with_suffix('.json')
        if side.exists() and path.exists():
            log=read(side)
            if log['item']==row and log['network']==job['digest'] and log['output']==digest(path):
                records.append(log)
                continue
        started=time.monotonic()
        if last!=row['input']:
            if digest(row['input'])!=row['sha256']:
                raise ValueError('Different normalized RGB image')
            im=cv.imread(row['input'],cv.IMREAD_UNCHANGED)
            last=row['input']
        a,pad=prepare(im,row['box'],row['mirror'])
        result=unpack(sess.run(None,{tensor.name:a}),row['mirror'])
        if sorted(result)!=sorted(job['fields']):
            raise ValueError('Unexpected DAViD channels')
        tmp=path.with_suffix('.part.npz')
        np.savez(tmp,**result,padding=pad)
        tmp.replace(path)
        log=dict(item=row,network=job['digest'],provider=sess.get_providers(),
                 elapsed_s=round(time.monotonic()-started,4),output=digest(path))
        write(side,log)
        records.append(log)
        print(i+1,len(job['items']),path.name,log['elapsed_s'],flush=True)
    write(plan.with_suffix('.done.json'),dict(plan=digest(plan),runtime=ort.__version__,items=records))


if __name__=='__main__':
    worker(Path(sys.argv[1]))
