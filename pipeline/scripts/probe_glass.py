"""Reverse the front and back reflections of a spectacle lens and the refracted corneal reflection."""
import sys
from pathlib import Path
import numpy as np
import bpy
from mathutils import Vector, geometry
from mathutils.bvhtree import BVHTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.trace_reflection import index, reflect, refract, MAIN
from scripts.common import CP,read,write,digest


class Optic:
    def __init__(self,obj):
        surface=obj.data
        m=obj.matrix_world
        normal=m.to_3x3().inverted().transposed()
        self.points=[m@v.co for v in surface.vertices]
        self.axes=[(normal@v.normal).normalized() for v in surface.vertices]
        surface.calc_loop_triangles()
        self.cells=[list(f.vertices) for f in surface.loop_triangles]
        self.tree=BVHTree.FromPolygons(self.points,self.cells,all_triangles=True,epsilon=1.e-9)

    def hit(self,start,direction,distance=2.):
        p,n,i,d=self.tree.ray_cast(start,direction,distance)
        if p is None:
            return None
        ids=self.cells[i]
        normal=geometry.barycentric_transform(p,*(self.points[v] for v in ids),*(self.axes[v] for v in ids))
        normal.normalize()
        return p,normal,d


EPS=.0000018


def transmit(surface,start,direction,ratio):
    hit=surface.hit(start+direction*EPS,direction)
    if not hit:
        return None
    p,n,_=hit
    ray=refract(direction,n,ratio)
    if ray is None:
        return None
    return p,ray


def paths(cam,sight,glass,cap,lid,wire,ior=1.475):
    hit=glass.hit(cam,sight)
    if not hit or wire.ray_cast(cam,sight,hit[2])[0] is not None:
        return
    p,n,_=hit
    front=reflect(sight,n)
    if front.y<-.18:
        yield 0,p,front,abs(n.dot(sight))
    medium=refract(sight,n,1./ior)
    if medium is None:
        return
    inner=glass.hit(p+EPS*medium,medium,.009)
    if not inner:
        return
    q,m,_=inner
    bounced=reflect(medium,m)
    rear=transmit(glass,q,bounced,ior)
    if rear and rear[1].y<-.18:
        yield 1,*rear,abs(m.dot(medium))
    direction=refract(medium,m,ior)
    if direction is None:
        return
    cap_hit=cap.hit(q,direction,.09)
    if not cap_hit:
        return
    r,t,d=cap_hit
    if lid.ray_cast(q,direction,max(0.,d-.00001))[0] is not None:
        return
    corneal=reflect(direction,t)
    start=r+corneal*.000007
    if (lid.ray_cast(start,corneal,.09)[0] is not None or
          wire.ray_cast(start,corneal,.09)[0] is not None):
        return
    point=transmit(glass,start,corneal,1./ior)
    exit_=transmit(glass,*point,ior) if point else (start,corneal)
    if exit_ and exit_[1].y<-.23:
        yield 2,*exit_,abs(t.dot(direction))


def trace(out):
    out.mkdir(exist_ok=True,parents=True)
    scene=bpy.context.scene
    fit=read(CP/'03_relief/fit.json')['cameras'][0]
    w,h,f=(fit[k] for k in ('width','height','focal_px'))
    cam=scene.camera
    origin=cam.matrix_world.translation
    turn=cam.matrix_world.to_quaternion()
    lid=index(bpy.data.objects[MAIN],True)
    rows=[]
    for j,eye in enumerate(read(CP/'06_features/fit.json')['eyes']):
        side=eye['side']
        lens=Optic(bpy.data.objects['Lens.'+side])
        cap=Optic(bpy.data.objects['Cornea.'+side])
        wire=index(bpy.data.objects['Eyewire.'+side])
        x,y,r=eye['observed']
        for v in range(max(0,round(y-2.4*r)),min(h,round(y+2.4*r))):
            for u in range(max(0,round(x-4.31*r)),min(w,round(x+4.31*r))):
                sight=turn@Vector(((u+.5-w*.5)/f,-(v+.5-h*.5)/f,-1.)).normalized()
                for kind,p,d,t in paths(origin,sight,lens,cap,lid,wire):
                    rows.append([j,kind,u,v,*p,*d,t])
    data=np.array(rows,'f').reshape(-1,11)
    path=out/'specular.npy'
    np.save(path,data)
    summary=dict(scene=digest(bpy.data.filepath),hash=digest(path),
          counts={str(i):[int(((data[:,0]==j)&(data[:,1]==i)).sum()) for j in range(2)] for i in range(3)},
          columns=['eye','interface','u','v','x_m','y_m','z_m','dx','dy','dz','cos_incident'],
          interfaces=['front','rear','cornea'])
    write(out/'trace.json',summary)
    print('Smooth reflections through measured lens and globe',summary['counts'])


if __name__=='__main__':
    trace(Path(sys.argv[sys.argv.index('--')+1]))
