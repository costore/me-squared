"""Trace rays to measured iris pixels through both spectacle boundaries and the cornea."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np
import bpy
from scripts.common import CP,read,write
from scripts.build_skin_material import MAIN


def refract(direction,normal,eta):
    # Normals from either side of a traversed interface must face the incident ray.
    norm=normal if direction.dot(normal)<0 else -normal
    c=-direction.dot(norm)
    k=1.-eta**2*(1.-c*c)
    if k<0:
        return None
    return (eta*direction+(eta*c-math.sqrt(k))*norm).normalized()


def reflect(direction,normal):
    return (direction-2.*direction.dot(normal)*normal).normalized()


def index(obj,evaluated=False):
    if evaluated:
        obj=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    matrix=obj.matrix_world
    geo=obj.data
    points=[matrix@v.co for v in geo.vertices]
    return BVHTree.FromPolygons(points,[tuple(f.vertices) for f in geo.polygons],epsilon=1.e-9)


def glass(lens,origin,direction):
    if lens is None:
        return origin,direction
    hit,n,_,_=lens.ray_cast(origin,direction)
    if hit is None:
        return origin,direction
    direction=refract(direction,n,1./1.475)
    if direction is None:
        return None,None
    hit,n,_,_=lens.ray_cast(hit+direction*.0000017,direction,.008)
    if hit is None:
        return None,None
    out=refract(direction,n,1.475)
    if out is None:
        return None,None
    return hit+out*.0000017,out


def trace(folder):
    # Use Cycles' actual saved surfaces. The geometric path is a proposal for a
    # studio reflector. A new path traced render is the final visibility check.
    s=bpy.context.scene
    cam=s.camera
    calibration=read(CP/'03_relief/fit.json')['cameras'][0]
    focal=calibration['focal_px']
    w=calibration['width']
    h=calibration['height']
    origin=cam.matrix_world.translation.copy()
    rotation=cam.matrix_world.to_quaternion()
    objects=bpy.data.objects
    lid=index(objects[MAIN],True)
    output=[]
    counts={}
    for eye in read(CP/'06_features/fit.json')['eyes']:
        label=eye['side']
        cn=index(objects['Cornea.'+label])
        lens=index(objects['Lens.'+label]) if objects.get('Lens.'+label) else None
        frame=index(objects['Eyewire.'+label]) if objects.get('Eyewire.'+label) else None
        x0,y0,r=eye['observed']
        for y in range(int(y0-r),int(y0+r+1)):
            for x in range(int(x0-r),int(x0+r+1)):
                if math.hypot(x-x0,y-y0)>r*1.04:
                    continue
                incident=rotation@Vector(((x+.5-w*.5)/focal,-(y+.5-h*.5)/focal,-1.)).normalized()
                start,entry=glass(lens,origin,incident)
                if start is None:
                    continue
                point,normal,face,d=cn.ray_cast(start,entry)
                if point is None or lid.ray_cast(start,entry,max(.0,d-.00001))[0] is not None:
                    continue
                bounce=reflect(entry,normal)
                ray=point+.000007*bounce
                if lid.ray_cast(ray,bounce,.082)[0] is not None:
                    continue
                if frame is not None and frame.ray_cast(ray,bounce,.079)[0] is not None:
                    continue
                pos,out=glass(lens,ray,bounce)
                if pos is None or out.y>-.37:
                    continue
                record=(0 if label=='R' else 1,x,y,*pos,*out,abs(entry.dot(normal)))
                output.append(record)
                counts[label]=counts.get(label,0)+1
    folder.mkdir(exist_ok=True,parents=True)
    np.save(folder/'returns.npy',np.array(output,dtype='f').reshape(-1,10))
    write(folder/'trace.json',dict(samples=counts,parent=s['version'],coordinate='Metres. Blender world. Camera rays use pixel centres.',
        columns=['side','u','v','x','y','z','dx','dy','dz','cosine']))
    print('Paths to iris pixels',counts)


if __name__=='__main__':
    trace(Path(sys.argv[sys.argv.index('--')+1]))
