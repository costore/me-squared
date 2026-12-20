"""Radiometric skin study under the capture and a second, fixed physical portrait rig."""
from .common import CP,ROOT,read,write,digest
import numpy as np

WORK=CP/'feedback'
OPT=read(ROOT/'configs/skin-transport.json')


def schedule(opt=OPT):
    from scipy.linalg import hadamard
    amplitude=np.asarray(opt['amplitude'])
    steps=1.+hadamard(8)*amplitude
    off=np.array([1.,1.,1.,1.,.0001,1.,1.,.0001])
    return [dict(gain=a.tolist(),reference=i==10) for i,a in enumerate(
                np.vstack([np.ones(8),steps,opt['test'],off,off]))]


def estimate(plates,opt=OPT):
    rows=np.asarray([q['gain'] for q in schedule(opt)])
    y=np.asarray(plates)
    if y.ndim!=4 or y.shape[-1]!=3 or len(y)!=len(rows) or not np.isfinite(y).all():
        raise ValueError('Unverified transport stack')
    m=np.linalg.inv(rows[1:9]-1.)
    field=np.einsum('kn,nhwc->hwck',m.astype('f'),y[1:9]-y[0])
    predicted=y[0]+np.einsum('hwck,k->hwc',field,rows[9]-1.)
    return field,np.mean(abs(y[9]-predicted),-1)


def recover(diffuse,reference,neutral,opt=OPT):
    from .regions import smooth
    if reference.shape!=diffuse.shape or reference.shape[-1]!=3:
        raise ValueError('Inconsistent controls')
    pigment=diffuse/np.maximum(reference,opt['epsilon'])*neutral
    low,high=opt['levels']
    confidence=smooth((reference.min(2)-low)/(high-low))
    return np.clip(pigment,0.,1.),confidence


def relative(img,weight,scale):
    from .regions import blur
    den=blur(weight,scale)
    mean=blur(img*weight[...,None],scale)/np.maximum(.00001,den[...,None])
    return (img/np.maximum(.00001,mean)-1.)*(weight>0.)[...,None]


def paired(rows):
    if len(rows)!=2 or [v['rig'] for v in rows]!=['capture','portrait']:
        return False
    return all(rows[0][k]==rows[1][k] for k in ['scene','camera','crop','device'])


def publish(temp,path,record):
    # The EXR is the commit marker. Remove a previous device pass only once the new render is ready.
    if not temp.is_file():
        raise FileNotFoundError(temp)
    path.unlink(missing_ok=True)
    write(path.with_suffix('.json'),record)
    temp.replace(path)


def window(view,opt=OPT):
    xy=np.asarray(view['ann']['outline'])
    h,w=view['rgb'].shape[:2]
    px=view['row']['face_width_px']/opt['width_px']
    top=np.min(np.asarray(view['ann']['hairline']).reshape(-1,2)[:,1])
    bottom=np.max(np.asarray(view['ann']['alar'])[:,1])
    margin=opt['margin']*px
    return [int(max(0,xy[:,0].min()-margin)),int(max(0,top-margin)),
            int(min(w,xy[:,0].max()+margin)),int(min(h,bottom+margin))]


def begin(src,area,view,rig,opt=OPT):
    from .waterline import border
    rect=window(view,opt)
    size=list(view['rgb'].shape[1::-1])
    path=area/'request.json'
    record=dict(resolution=size,model=digest(src/'portrait.blend'),crop=rect,border=border(rect,size),
                steps=schedule(opt),settings=opt,rig=rig)
    if path.exists():
        if read(path)!=record:
            raise ValueError('A different study exists')
    else:
        write(path,record)
    return record


def entries(area,info):
    stamp=digest(area/'request.json')
    result={}
    for i in range(len(info['steps'])):
        path=area/f'{i:02d}.exr'
        if path.is_file():
            doc=read(path.with_suffix('.json'))
            if (doc['number']!=i or doc['stamp']!=stamp or digest(path)!=doc['sha'] or
                doc['rig']!=info['rig'] or doc['crop']!=info['crop'] or doc['scene']!=info['model'] or
                (result and doc['camera']!=next(iter(result.values()))['camera'])):
                raise ValueError('Changed camera, light, material or source')
            result[i]=doc
    return result


def capture(src,lab,view,opt=OPT):
    import os
    from .runtime import blender
    areas=[lab/label for label in opt['rigs']]
    info=[begin(src,a,view,k,opt) for a,k in zip(areas,opt['rigs'],strict=True)]
    n=len(info[0]['steps'])
    def execute(cpu):
        selected=[]
        for area,request in zip(areas,info,strict=True):
            done=entries(area,request)
            need=[i for i in range(n) if i not in done or (cpu and done[i]['device']!='CPU')]
            for j in range(0,len(need),6):
                idx=need[j:j+6]
                tag='-cpu' if cpu else ''
                blender('Skin light response '+area.name,'probe_skin_transport',area,*idx,file=src/'portrait.blend',
                        log=area/f'pass{tag}-{idx[0]:02d}.log')
            final=entries(area,request)
            if len(final)!=n:
                raise ValueError('Missing radiometric passes')
            selected.append([final[j] for j in range(n)])
        return selected
    result=execute(False)
    same=lambda data:all(paired(list(cols)) for cols in zip(*data,strict=True)) and len(
        {v['device'] for row in data for v in row})==1
    if not same(result):
        device=os.environ.get('PORTRAIT_DEVICE')
        try:
            os.environ['PORTRAIT_DEVICE']='CPU'
            result=execute(True)
        finally:
            if device is None:
                os.environ.pop('PORTRAIT_DEVICE',None)
            else:
                os.environ['PORTRAIT_DEVICE']=device
    if not same(result):
        raise ValueError('Camera or device changed between material exposures')
    proof=dict(labels=opt['rigs'],source=src.name,device=result[0][0]['device'],crop=info[0]['crop'],passes=result)
    write(lab/'captured.json',proof)
    return proof
