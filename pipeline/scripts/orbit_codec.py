"""Encode, decode and rank real H.264 files against the same rendered PNGs."""
import os,shutil,hashlib
import numpy as np
from .common import ROOT,read,write,digest

OPT=read(ROOT/'configs/orbit-codec.json')


def compare(a,b,opt=OPT):
    """Input RGB, full range. A high-pass energy ratio alone can reward ringing."""
    import cv2 as cv
    if (any(not isinstance(q,np.ndarray) or q.ndim!=3 or q.shape[2]!=3 or q.dtype!=np.uint8
            for q in (a,b)) or a.shape!=b.shape):
        raise ValueError('Expected paired RGB8 frames')
    h,w=a.shape[:2]
    half=min(w//2,int(round(h*.5*opt['crop_width'])))
    if half<8:
        raise ValueError('Insufficient head support')
    s=slice(w//2-half,w//2+half)
    def detail(image):
        f=image[:,s]
        y=cv.transform(f.astype('f'),np.float32([[.2126,.7152,.0722]]))
        signal=y-cv.GaussianBlur(y,(0,0),opt['sigma'])
        small=cv.resize(f,(half//2,h//4),interpolation=cv.INTER_AREA)
        return signal,cv.cvtColor(small.astype('f')/255.,cv.COLOR_RGB2Lab)
    original,lab=detail(a)
    decoded,colour=detail(b)
    error=lab-colour
    area=original.size
    energy=float(np.sum(original**2,dtype='d'))
    if energy<area*.003:
        raise ValueError('Insufficient luminance variation in the orbit')
    rel=float(np.sqrt(np.sum((decoded-original)**2,dtype='d')/energy))
    gain=float(np.sum(original*decoded,dtype='d')/energy)
    return dict(mean_rgb=float(cv.absdiff(a[:,s],b[:,s]).mean()),
           delta_e=float(np.sqrt(np.sum(error*error,2)).mean()),edge_error=rel,gain=gain,
           gain_error=abs(1.-gain),psnr_db=float(cv.PSNR(a,b)))


def best(rows,tie):
    good={k:q for k,q in rows.items() if q['ok'] and np.isfinite(q['score']) and q['bytes']>0}
    if not good or tie<0:
        raise ValueError('No viable round-trip encoding')
    low=min(q['score'] for q in good.values())
    return min((k for k,q in good.items() if q['score']<=low+tie),key=lambda k:good[k]['bytes'])


def assess(data,size,options=OPT):
    if not data:
        raise ValueError('No encoded frames decoded')
    scores={key:float(np.mean([x[key] for x in data]))
            for key in ('mean_rgb','edge_error','delta_e','gain','gain_error','psnr_db')}
    low=min(x['psnr_db'] for x in data)
    ok=(low>=options['minimum_psnr'] and max(x['delta_e'] for x in data)<=options['maximum_delta_e']
             and min(x['gain'] for x in data)>=options['minimum_gain'])
    return dict(**scores,bytes=size,min_psnr=low,ok=ok,
             score=sum(f*scores[k] for k,f in options['weights'].items()))


def decode(source,path,fps,count,resolution,opt=OPT,on_frame=None):
    import cv2 as cv, imageio_ffmpeg
    # Use the actual declared 709 coefficients on decode, avoiding the
    # decoder's resolution-dependent default YCbCr conversion.
    cv.setNumThreads(1)
    frames=imageio_ffmpeg.read_frames(str(path),pix_fmt='rgb24',input_params=['-threads','3'],
       output_params=['-vsync','0','-vf','scale=in_color_matrix=bt709:in_range=limited:out_range=full,format=rgb24','-threads','2'])
    data=[]
    try:
        meta=next(frames)
        if (list(meta['size'])!=list(resolution) or abs(meta['fps']-fps)>.001 or
                meta['codec']!='h264' or 'yuv420p' not in meta['pix_fmt']):
            raise ValueError('Different movie settings')
        w,h=resolution
        for i,buf in enumerate(frames):
            a=cv.imread(str(source/f'{i:04d}.png'))
            if a is None or a.shape!=(h,w,3):
                raise ValueError('Missing encoded source frame '+str(i))
            b=np.frombuffer(buf,'u1').reshape(h,w,3)
            data.append(compare(cv.cvtColor(a,cv.COLOR_BGR2RGB),b,opt))
            if on_frame is not None:
                on_frame(i,b)
    finally:
        frames.close()
    if len(data)!=count:
        raise ValueError('Truncated orbital video')
    return data


def jobs(source,fps,crf,count,resolution,opt):
    profile_names=set()
    root=source/'encode'
    token=hashlib.sha256()
    for i in range(count):
        token.update(digest(source/f'{i:04d}.png').encode())
    for cfg in opt['profiles']:
        name=cfg['name']
        if not name.replace('_','').isalnum() or name in profile_names or cfg['tune'] not in ('','film','grain'):
            raise ValueError('Invalid codec candidate')
        profile_names.add(name)
        quality=crf+cfg['offset']
        kernel=cfg.get('filter')
        chroma=cfg.get('chroma',0)
        if (not 0<=quality<=51 or kernel not in (None,'spline','area','lanczos','bicubic')
                or type(chroma)!=int or abs(chroma)>8):
            raise ValueError('Invalid H.264 quality')
        settings=dict(q=quality,tune=cfg['tune'],dark=cfg['dark'],source=token.hexdigest(),
                     filter=kernel,chroma=chroma,
                     frames=count,fps=fps,resolution=resolution)
        yield name,root/name/'orbit.mp4',settings


def verify(clip,request,options=OPT):
    path=clip.parent/'metrics.json'
    record=read(path)
    if (record.get('settings')!=request or record.get('sha')!=digest(clip) or
          len(record.get('frames',[]))!=request['frames'] or record.get('options')!=options or
          record.get('summary')!=assess(record['frames'],clip.stat().st_size,options)):
        raise ValueError('Invalid codec measurement '+str(clip))
    return record['summary']


def choose(source,fps,crf,count,resolution,options,build):
    from .movie import encode
    trials={}
    proofs={}
    for key,dest,settings in jobs(source,fps,crf,count,resolution,options):
        note=dest.parent/'metrics.json'
        if build and not note.exists():
            encode(source,dest,fps,settings['q'],count,tune=settings['tune'],dark=settings['dark'],
                   kernel=settings['filter'],chroma=settings['chroma'])
            data=decode(source,dest,fps,count,resolution,options)
            row=assess(data,dest.stat().st_size,options)
            write(note,dict(options=options,sha=digest(dest),settings=settings,frames=data,summary=row))
            print('Measured H.264',key,row,flush=True)
        trials[key]=verify(dest,settings,options)
        proofs[key]=digest(note)
    choice=best(trials,options['tie'])
    file=source/'encode'/choice/'orbit.mp4'
    return dict(choice=choice,sha=digest(file),trials=trials,evidence=proofs,
                matrix='bt709',range='limited',pixels='yuv420p')


def publish(source,path,fps,crf,count,resolution,options=OPT):
    result=choose(source,fps,crf,count,resolution,options,True)
    winner=source/'encode'/result['choice']/'orbit.mp4'
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial.mp4')
    shutil.copyfile(winner,temp)
    if digest(temp)!=result['sha']:
        raise ValueError('Video copy is incomplete')
    os.replace(temp,path)
    return result


def confirm(source,path,result,fps,crf,count,resolution,options=OPT):
    if result!=choose(source,fps,crf,count,resolution,options,False) or result['sha']!=digest(path):
        raise ValueError('Wrong orbital film selection')
