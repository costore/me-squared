"""A constant-speed orbit around a stationary portrait and an independently decoded H.264 check."""
from pathlib import Path
import math
import subprocess
import json
from .common import CP,OUT,REPORT,CONFIG,ROOT,digest,read,write

FRAMES=CP/'15_orbit'
MOVIE=OUT/'videos'/'turntable.mp4'


def poses(count,target,distance,elevation,focus_offset):
    if count<3 or distance<=focus_offset or distance<.1 or not 0<focus_offset<.2:
        raise ValueError('Invalid camera orbit')
    alpha=math.radians(elevation)
    result=[]
    for i in range(count):
        azimuth=360.*i/count
        phi=math.radians(azimuth)
        ray=[math.sin(phi)*math.cos(alpha),-math.cos(phi)*math.cos(alpha),math.sin(alpha)]
        def point(radius):
            return [x+radius*t for x,t in zip(target,ray)]
        result.append(dict(degrees=azimuth,target=target,position=point(distance),focus=point(focus_offset)))
    return result


def cached(frame,request):
    if not frame.is_file() or not frame.with_suffix('.json').is_file():
        return False
    try:
        meta=read(frame.with_suffix('.json'))
    except (OSError,ValueError,TypeError):
        return False
    return all(meta.get(key)==value for key,value in request.items()) and meta.get('sha256')==digest(frame)


def encode(frames,output,fps,crf,count,*,tune='',dark=False,kernel=None,chroma=0):
    import imageio_ffmpeg
    if not all((frames/f'{i:04d}.png').is_file() for i in range(count)):
        raise ValueError('Missing orbit frame')
    output.parent.mkdir(exist_ok=True,parents=True)
    temporary=output.with_name('.'+output.stem+'.partial.mp4')
    vf='scale=in_range=full:out_range=limited:out_color_matrix=bt709'
    if kernel:
        vf+=':flags='+kernel+'+accurate_rnd+full_chroma_int'
    command=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-nostdin','-y',
        '-framerate',str(fps),'-start_number','0','-i',str(frames/'%04d.png'),
        '-vframes',str(count),'-an','-vf',vf+',format=yuv420p',
        '-c:v','libx264','-crf',str(crf),'-preset','slow','-threads','10','-color_primaries','bt709',
        '-color_trc','bt709','-colorspace','bt709','-movflags','+faststart',
        '-metadata','title=Portrait | 360 degree camera orbit']
    if tune:
        command.extend(['-tune',tune])
    params=['aq-mode=3'] if dark else []
    if chroma:
        params.append('chroma-qp-offset='+str(chroma))
    if params:
        command.extend(['-x264-params',':'.join(params)])
    command.append(str(temporary))
    subprocess.run(command,check=True)
    temporary.replace(output)


def verify_movie(frames,path,count,fps,resolution):
    import numpy as np
    import cv2 as cv
    cap=cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError('Unplayable orbit')
    try:
        actual=cap.get(cv.CAP_PROP_FPS)
        if abs(actual-fps)>.001:
            raise ValueError('Incorrect frame rate')
        metrics=[]
        previews=[]
        while True:
            ok,im=cap.read()
            if not ok:
                break
            if list(im.shape[1::-1])!=list(resolution):
                raise ValueError('Unexpected video frame size')
            sequence=len(metrics)
            image=cv.imread(str(frames/f'{sequence:04d}.png'))
            if image is None or image.shape!=im.shape:
                raise ValueError('Encoded image has no matching source')
            if im.std()<2.:
                raise ValueError('Empty frame '+str(sequence))
            psnr=cv.PSNR(image,im)
            metrics.append(float(psnr))
            previews.append(cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(136,76),interpolation=cv.INTER_AREA))
    finally:
        cap.release()
    if len(metrics)!=count:
        raise ValueError('Incorrect video frame count')
    gray=np.stack(previews).astype('f')
    grad=abs(gray-np.roll(gray,1,axis=0)).mean((1,2))
    if grad.min()<.025 or min(metrics)<29.:
        raise ValueError('Frozen frame or poor correspondence between Cycles and video')
    return dict(sha256=digest(path),frames=len(metrics),fps=actual,dimensions=resolution,
        duration_s=len(metrics)/actual,codec='H.264',min_psnr_db=min(metrics),mean_psnr_db=np.mean(metrics),
        frame_to_frame_gray_percentiles=np.percentile(grad,[0,50,90,100]),
        loop_boundary_gray=grad[0],frame_psnr_db=metrics)


def contact_sheet(frames,path,count):
    from PIL import Image,ImageDraw,ImageFont
    sheet=Image.new('RGB',(936,1200),'#18202a')
    font=ImageFont.truetype('DejaVuSans.ttf',17)
    draw=ImageDraw.Draw(sheet)
    for i in range(12):
        k=round(i*count/12.)
        row,col=divmod(i,3)
        x,y=col*312+6,row*300+6
        with Image.open(frames/f'{k:04d}.png') as frame:
            w,h=frame.size
            half=round(h*1.15/2.)
            patch=frame.crop((w//2-half,0,w//2+half,h)).resize((300,261),Image.Resampling.LANCZOS)
            sheet.paste(patch,(x,y))
        draw.text((x+150,y+277),str(round(k/count*360))+'°',fill='#e1d6c6',font=font,anchor='mm')
    sheet.save(path)


def inspect_frames(folder,source,options):
    import numpy as np
    record=read(folder/'orbit.json')
    if record['source_digest']!=digest(source):
        raise ValueError('Turntable came from a different Blender file')
    cfg=options['orbit']
    if 'lens_mm' in cfg and (record['settings']!=cfg or not math.isclose(cfg['lens_mm'],record['lens_mm'],abs_tol=1.e-4)):
        raise ValueError('Changed intrinsics or elevation on turntable')
    cameras=poses(options['frames'],cfg['target_m'],cfg['radius_m'],cfg['elevation_deg'],cfg['focus_offset_m'])
    times=[]
    for i,pose in enumerate(cameras):
        frame=folder/f'{i:04d}.png'
        label=read(frame.with_suffix('.json'))
        expected=dict(frame=i,version=record['version'],source_digest=record['source_digest'],
            angle_deg=pose['degrees'],resolution=record['resolution'])
        if 'samples' in record:
            expected.update(samples=record['samples'],settings=cfg,lens_mm=record['lens_mm'])
        if (not cached(frame,expected) or not np.allclose(label['camera_m'],pose['position'],atol=1.e-6)
                or not np.allclose(label['forward'],np.subtract(pose['target'],pose['position'])/cfg['radius_m'],atol=3.e-6)):
            raise ValueError('Incorrect orbital camera at frame '+str(i))
        times.append(label['seconds'])
    return record,dict(total_render_s=sum(times),mean_frame_s=float(np.mean(times)),poses_verified=len(times))


def main():
    options=dict(CONFIG['render'],orbit=read(FRAMES/'framing.json')['track'])
    n=options['frames']
    from . import orbit_codec,orbit_continuity
    source=OUT/'digital_human.blend'
    record,metadata=inspect_frames(FRAMES,source,options)
    pixels=digest(FRAMES/'pixels.json')
    motion=orbit_continuity.proof(FRAMES,source,options)
    if pixels!=motion['pixel_record']:
        record,metadata=inspect_frames(FRAMES,source,options)
    codec=orbit_codec.publish(FRAMES,MOVIE,options['fps'],options['orbit']['crf'],n,record['resolution'])
    check=verify_movie(FRAMES,MOVIE,n,options['fps'],record['resolution'])
    contact_sheet(FRAMES,MOVIE.with_suffix('.png'),n)
    write(MOVIE.with_suffix('.json'),dict(**metadata,**check,scene=record,continuity=motion,encoding=codec))
    print(metadata,check['frames'],check['min_psnr_db'],flush=True)


if __name__=='__main__':
    main()
