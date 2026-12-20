"""Calibrate the two rendered irises under physical gaze rotations in Cycles."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from mathutils import Matrix
from scripts import scene
from scripts.common import read,write,digest


def turn(params):
    yaw,pitch=params
    return Matrix.Rotation(yaw,4,'Y')@Matrix.Rotation(-pitch,4,'X')


def measure(folder):
    spec=read(folder/'inputs.json')
    if spec['sha256']!=digest(bpy.data.filepath):
        raise ValueError('Unmatched portrait geometry')
    s=bpy.context.scene
    s.render.use_persistent_data=True
    w,h=spec['frame']
    pupils=spec['registered']
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.border_min_x=max(0.,min((x-4.1*r)/w for x,y,r in pupils))
    s.render.border_max_x=min(1.,max((x+4.1*r)/w for x,y,r in pupils))
    s.render.border_min_y=max(0.,1.-max((y+2.19*r)/h for x,y,r in pupils))
    s.render.border_max_y=min(1.,1.-min((y-2.19*r)/h for x,y,r in pupils))
    s.cycles.samples=spec['samples']
    s.cycles.use_adaptive_sampling=False
    device=scene.device()
    poses={}
    for side in 'RL':
        ob=bpy.data.objects['Gaze.'+side]
        old=spec['prior'].get(side,[0.,0.])
        base=ob.matrix_world@turn(old).inverted()
        poses[side]=(ob,old,base)
    hashes={}
    for i,displacement in enumerate(spec['poses']):
        for obj,prior,base in poses.values():
            obj.matrix_world=base@turn([d+p for d,p in zip(displacement,prior)])
        target=folder/('%02d.png'%i)
        if not target.is_file():
            partial=target.with_suffix('.working.png')
            scene.render(partial)
            partial.replace(target)
        hashes[target.name]=digest(target)
        print('Gaze calibration',i+1,len(spec['poses']),flush=True)
    # Additional ID rays isolate iris displacement independently of skin, shadow,
    # view-dependent reflections and the dark-to-light estimator's bias.
    from scripts.probe_ocular import measure as encode
    labels={}
    active=False
    for i,displacement in enumerate(spec['poses']):
        for obj,prior,base in poses.values():
            obj.matrix_world=base@turn([d+p for d,p in zip(displacement,prior)])
        target=folder/('id_%02d.png'%i)
        if not target.exists():
            partial=target.with_suffix('.working.png')
            if not active:
                encode(partial)
                active=True
            else:
                scene.render(partial)
            partial.replace(target)
        labels[target.name]=digest(target)
    write(folder/'complete.json',dict(source=digest(folder/'inputs.json'),png=hashes,material=labels,device=device))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
