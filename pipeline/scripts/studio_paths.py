"""Measure the view-dependent directions of studio light via two lenses and the actual corneas."""
from pathlib import Path
import sys
import numpy as np
import bpy
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import CP,read,write,digest
from scripts.probe_glass import Optic,paths,index,reflect,MAIN
from scripts.photography import apply


def exposed(cam,ray,cap,lid):
    result=cap.hit(cam,ray)
    if not result:
        return
    p,t,d=result
    if lid.ray_cast(cam,ray,max(0.,d-.00001))[0] is not None:
        return
    out=reflect(ray,t)
    if out.y<-.23 and lid.ray_cast(p+out*.000007,out,.07)[0] is None:
        yield 2,p,out,abs(t.dot(ray))


def eye_samples(camera,fit,opt,spectacles):
    """Cover the projected iris plus the spectacle lens area in front of the eye."""
    frame=bpy.data.objects['Gaze.'+fit['side']].matrix_world
    z=np.sqrt(fit['radius']**2-fit['iris']**2)*.001
    origin=camera.matrix_world.translation
    aim=frame@Vector((0.,0.,z))
    angle=camera.matrix_world.to_quaternion()
    x=angle@Vector((1.,0.,0.))
    # Local camera -Y is down, regardless of the azimuth and elevation.
    y=angle@Vector((0.,-1.,0.))
    scale=.001*fit['iris']
    from scripts.studio_reflex import window
    across,down=window(opt['grid'],spectacles,opt)
    for u in across:
        middle=aim-origin+float(scale*u)*x
        for v in down:
            ray=(middle+float(scale*v)*y).normalized()
            yield u,v,ray


def run(base):
    spec=base/'paths.json'
    request=read(spec)
    if request['scene']!=digest(bpy.data.filepath):
        raise ValueError('Unexpected optical model')
    apply(request['profile'])
    bpy.context.view_layer.update()
    opt=request['options']
    lid=index(bpy.data.objects[MAIN],True)
    rows=[]
    for k,eye in enumerate(read(CP/'06_features/fit.json')['eyes']):
        side=eye['side']
        cap=Optic(bpy.data.objects['Cornea.'+side])
        corrected=bpy.data.objects.get('Lens.'+side) is not None
        if corrected:
            lens=Optic(bpy.data.objects['Lens.'+side])
            wire=index(bpy.data.objects['Eyewire.'+side])
        for j,view in enumerate(opt['views']):
            if view=='eye' and side!='R':
                continue
            target='Camera • reference' if view=='matched' else 'Portrait • '+view.removeprefix('bare_')
            camera=bpy.data.objects[target]
            origin=camera.matrix_world.translation
            bare=not corrected or view.startswith('bare_') or view=='eye'
            start=len(rows)
            for u,v,ray in eye_samples(camera,eye,opt,not bare):
                hits=exposed(origin,ray,cap,lid) if bare else paths(origin,ray,lens,cap,lid,wire)
                for kind,p,d,cosine in hits:
                    rows.append([j,k,kind,u,v,*p,*d])
            print('Returns',side,view,len(rows)-start,flush=True)
    data=np.array(rows,'f').reshape(-1,11)
    file=base/'paths.npy'
    np.save(file,data)
    write(base/'directions.json',dict(params=digest(spec),hash=digest(file),shape=list(data.shape),
              columns=['view','eye','interface','u','v','x_m','y_m','z_m','dx','dy','dz']))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
