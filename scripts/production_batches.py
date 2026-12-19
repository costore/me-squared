"""Bound consecutive renders per HIP process. Persist verified tiles and frame cameras."""
from contextlib import contextmanager
import os
from .common import ROOT,REPORT,read,write,digest
from .runtime import blender
from .movie import cached

OPT=read(ROOT/'configs/batches.json')


def preferred():
    return (os.getenv('PORTRAIT_DEVICE') or read(REPORT/'environment.json')['render']['cycles']).upper()


def next_block(done,limit):
    if limit<=0:
        raise ValueError('A render group must contain at least one job')
    return [i for i,completed in enumerate(done) if not completed][:limit]


def backend(device,history,opt=OPT):
    n=opt['max_fallbacks']
    if device!='HIP' or (len(history)>=n and all(x=='CPU' for x in history[-n:])):
        return 'CPU'
    return 'HIP'


@contextmanager
def on(device):
    previous=os.getenv('PORTRAIT_DEVICE')
    try:
        os.environ['PORTRAIT_DEVICE']=device
        yield
    finally:
        if previous is None:
            os.environ.pop('PORTRAIT_DEVICE',None)
        else:
            os.environ['PORTRAIT_DEVICE']=previous


def receipt(folder,block,done,digits):
    chosen=[i for i in block if i<len(done)]
    if not chosen or not all(done[i] for i in chosen):
        raise ValueError('Incomplete Blender render group')
    devices={read(folder/(str(i).zfill(digits)+'.json'))['device'] for i in chosen}
    if devices-{'CPU','GPU'}:
        raise ValueError('Unexpected device')
    return 'CPU' if 'CPU' in devices else 'GPU'


def tile_list(folder,plan):
    from .plates import fresh
    manifest=folder/'manifest.json'
    if not manifest.is_file() or read(manifest).get('request')!=plan:
        return None
    tiles=read(manifest)['tiles']
    return [fresh(folder/('%03d.png'%t['index']),dict(**plan,tile=t)) for t in tiles]


def plate(scene,name,edge,samples,maximum,margin,storage,out,opt=OPT):
    from .plates import request,fresh,create
    plan=request(scene,name,edge,samples,maximum,margin)
    folder=storage/name
    device=preferred()
    if device=='HIP' and not fresh(out/(name+'.png'),plan):
        write(folder/'request.json',plan)
        done=tile_list(folder,plan)
        history=[]
        while not done or not all(done):
            if backend(device,history,opt)=='CPU':
                with on('CPU'):
                    return create(scene,name,edge,samples,maximum,margin,storage=storage,out=out)
            chosen=next_block(done if done else [False]*opt['tiles'],opt['tiles'])
            tag='group-%03d'%chosen[0]
            blender('plate-'+name+'-'+tag,'regions_cycles',folder,*chosen,file=scene,log=folder/(tag+'.log'))
            done=tile_list(folder,plan)
            if not done:
                raise ValueError('Missing plate manifest')
            history.append(receipt(folder,chosen,done,3))
    return create(scene,name,edge,samples,maximum,margin,storage=storage,out=out)


def finished(folder,record):
    return [cached(folder/('%04d.png'%i),dict(record,frame=i)) for i in range(record['count'])]


def orbit(scene,folder,render,indices=None,opt=OPT):
    """A CPU retry keeps the sample budget of its neighbours to avoid temporal flicker."""
    device=preferred()
    size=render['video_size']
    cfg=render['orbit']
    count=render['frames']
    samples=max(10,round(render['video_samples']*(1. if device=='HIP' else .66)))
    layout=dict(source_digest=digest(scene),count=count,settings=cfg,
        resolution=[2*round(size*cfg['aspect']/2),size],fps=render['fps'],samples=samples)
    folder.mkdir(exist_ok=True,parents=True)
    write(folder/'track.json',cfg)
    chosen=set(range(count)) if indices is None else set(indices)
    if not chosen or min(chosen)<0 or max(chosen)>=count:
        raise ValueError('Invalid orbit selection')
    def current():
        return [i not in chosen or flag for i,flag in enumerate(finished(folder,layout))]
    done=current()
    history=[]
    while not all(done):
        active=backend(device,history,opt)
        block=next_block(done,opt['frames'] if active=='HIP' else count)
        tag='orbit-%04d'%block[0]
        with on(active):
            blender(tag,'turntable','--folder',folder,'--size',size,'--frames',count,
                    '--fixed-samples',samples,'--track',folder/'track.json','--choose',*block,file=scene,log=folder/(tag+'.log'))
        done=current()
        history.append(receipt(folder,block,done,4))
    return layout
