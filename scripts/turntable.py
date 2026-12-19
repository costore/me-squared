"""Cycles-only static head turntable. Never keyframe or modify the saved portrait."""
import sys,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from mathutils import Vector
from scripts import studio,scene
from scripts.common import CONFIG,read,write,digest
from scripts.publish import TITLES
from scripts.movie import FRAMES,poses,cached


def render(frames,options,only=None,fixed=None):
    frames.mkdir(exist_ok=True,parents=True)
    if bpy.context.scene.name!=TITLES[0]:
        raise ValueError('Use the portrait scene, not the reference setup')
    cfg=options['orbit']
    s=bpy.context.scene
    device=scene.device()
    samples=max(10,round(options['video_samples']*(1. if device=='GPU' else .66)))
    if fixed is not None:
        samples=max(10,int(fixed))
    s.cycles.samples=samples
    s.cycles.adaptive_threshold=cfg['adaptive']
    s.cycles.adaptive_min_samples=min(samples,10)
    s.render.image_settings.color_depth='8'
    s.render.resolution_y=options['video_size']
    s.render.resolution_x=2*round(s.render.resolution_y*cfg['aspect']/2)
    s.render.resolution_percentage=100
    s.render.use_persistent_data=True
    cam=s.camera
    if 'lens_mm' in cfg:
        cam.data.lens=cfg['lens_mm']
    cam.data.sensor_fit='VERTICAL'
    cam.data.sensor_height=36.
    cam.data.dof.aperture_fstop=cfg['f_stop']
    data=dict(version=s['version'],source_digest=digest(Path(bpy.data.filepath)),
              resolution=[s.render.resolution_x,s.render.resolution_y],camera=cam.name,
              settings=cfg,count=options['frames'],fps=options['fps'],lens_mm=cam.data.lens,
              axis='Z',renderer='Cycles',samples=samples,motion='Camera only. Mesh and lights are stationary.')
    trajectory=poses(options['frames'],cfg['target_m'],cfg['radius_m'],cfg['elevation_deg'],cfg['focus_offset_m'])
    for i,pose in enumerate(trajectory):
        if only is not None and i not in only:
            continue
        path=frames/f'{i:04d}.png'
        request={**data,'frame':i,'angle_deg':pose['degrees']}
        if cached(path,request):
            continue
        start=time.monotonic()
        studio.orbit(cam,pose['degrees'],cfg['elevation_deg'],cfg['radius_m'],pose['target'],pose['focus'])
        bpy.context.view_layer.update()
        forward=cam.matrix_world.to_quaternion()@Vector((0.,0.,-1.))
        partial=path.with_name('.'+path.stem+'.partial.png')
        scene.render(partial)
        partial.replace(path)
        write(path.with_suffix('.json'),dict(**request,seconds=time.monotonic()-start,
              device=device,sha256=digest(path),camera_m=list(cam.location),
              forward=list(forward),focus_m=cam.data.dof.focus_distance))
        print('Frame',i+1,'of',len(trajectory),flush=True)
    write(frames/'orbit.json',data)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=FRAMES)
    parser.add_argument('--size',type=int)
    parser.add_argument('--frames',type=int)
    parser.add_argument('--samples',type=int)
    parser.add_argument('--track',type=Path)
    parser.add_argument('--fixed-samples',type=int)
    parser.add_argument('--choose',type=int,nargs='+')
    opt=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    config=dict(CONFIG['render'])
    if opt.track:
        config['orbit']=read(opt.track)
    for key,value in [('video_size',opt.size),('frames',opt.frames),('video_samples',opt.samples)]:
        if value:
            config[key]=value
    render(opt.folder,config,opt.choose,opt.fixed_samples)
