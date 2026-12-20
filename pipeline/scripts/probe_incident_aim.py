"""Map front-surface reflection directions of the actual curved spectacles."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from mathutils import Vector
from scripts import probe_ambient_portrait as source,trace_reflection as optics
from scripts.common import CP,read,digest,write


def measure(path):
    spec=read(path)
    if (spec['worker']!=digest(__file__) or spec['edges']!=digest(optics.__file__)
        or spec['source']!=digest(bpy.data.filepath)):
        raise ValueError('Modified trace or source')
    scene=bpy.data.scenes[spec['state']['name']]
    bpy.context.window.scene=scene
    bpy.context.view_layer.update()
    if source.state(scene)!=spec['state']:
        raise ValueError('Wrong original capture')
    fit=read(CP/'03_relief/fit.json')['cameras'][0]
    w,h=fit['width'],fit['height']
    f=fit['focal_px']
    cam=scene.camera.matrix_world
    origin=cam.translation.copy()
    q=cam.to_quaternion()
    options=spec['options']
    surfaces={}
    for side,(l,t,r,b) in zip('RL',options['lens_boxes'],strict=True):
        lens=optics.index(bpy.data.objects['Lens.'+side],True)
        rays=[]
        for j in range(t,b,options['stride']):
            for i in range(l,r,options['stride']):
                d=q@Vector(((i+.5-w*.5)/f,-(j+.5-h*.5)/f,-1.)).normalized()
                hit,normal,face,distance=lens.ray_cast(origin,d)
                if hit is not None:
                    rays.append(tuple(optics.reflect(d,normal)))
        if len(rays)<options['per_side']:
            raise ValueError('Insufficient lens coverage '+str((side,len(rays))))
        surfaces[side]=np.asarray(rays,'f')
        if not np.allclose(np.linalg.norm(surfaces[side],axis=1),1.,atol=2e-6):
            raise ValueError('Not a unit vector')
    result=path.with_name('directions.npz')
    np.savez(result,**surfaces)
    write(path.with_name('collected.json'),dict(spec=digest(path),vectors=digest(result),
          counts={k:len(a) for k,a in surfaces.items()}))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
