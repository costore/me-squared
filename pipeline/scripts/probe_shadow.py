"""Line-of-sight test on opaque eyewear and the visible receiver, evaluated in Blender."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scripts.common import read,write,digest,CP
from scripts.build_skin_material import MAIN
from scripts.trace_reflection import index,glass


def combine(objects):
    vertices=[]
    polygons=[]
    graph=bpy.context.evaluated_depsgraph_get()
    for raw in objects:
        obj=raw.evaluated_get(graph)
        size=len(vertices)
        vertices.extend(obj.matrix_world@v.co for v in obj.data.vertices)
        polygons.extend([tuple(v+size for v in poly.vertices) for poly in obj.data.polygons])
    if not vertices:
        raise ValueError('No rims in the scene')
    return BVHTree.FromPolygons(vertices,polygons,epsilon=1.e-8)


def blocked(tree,p,source):
    v=source-p
    return tree.ray_cast(p,v,v.length)[0] is not None


def project(coords,tree,targets):
    s=bpy.context.scene
    cam=s.camera
    origin=cam.matrix_world.translation.copy()
    rotation=cam.matrix_world.to_quaternion()
    calibration=read(CP/'03_relief/fit.json')['cameras'][0]
    focal=calibration['focal_px']
    w,h=calibration['width'],calibration['height']
    eyes=[index(bpy.data.objects['Lens.'+side]) for side in ['R','L']]
    pts=np.zeros((len(coords),3),'f')
    nrm=pts.copy()
    for i,(x,y) in enumerate(coords):
        ray=rotation@Vector(((x+.5-w*.5)/focal,-(y+.5-h*.5)/focal,-1.)).normalized()
        if blocked(targets,origin,origin+ray*.86):
            continue
        start,entry=glass(eyes[int(x>=w*.5)],origin,ray)
        if start is None:
            continue
        point,normal,face,d=tree.ray_cast(start,entry)
        if point is None or normal.dot(entry)>-.13:
            continue
        pts[i]=point
        nrm[i]=normal
    return pts,nrm


def measure(folder):
    spec=read(folder/'spec.json')
    if digest(bpy.data.filepath)!=spec['file']:
        raise RuntimeError('A different scene was loaded during angular sampling')
    xy=np.load(folder/'receiver.npy')
    geom=index(bpy.data.objects[MAIN],True)
    eyewear=[ob for ob in bpy.data.collections['05 • Spectacles'].objects
             if ob.type=='MESH' and not ob.hide_render and not ob.name.startswith(('Lens.','Nose rest'))]
    frame=combine(eyewear)
    p,n=project(xy.reshape(-1,2),geom,frame)
    ok=np.linalg.norm(n,axis=1)>.01
    vertices=[Vector(point) for point in p]
    visible=np.flatnonzero(ok)
    positions=np.array([item['position'] for item in spec['layout']],'f')
    occ=np.zeros((len(positions),len(p)),bool)
    power=np.zeros_like(occ,dtype='f')
    for j,q in enumerate(positions):
        incoming=q-p
        intensity=np.maximum(0.,np.sum(incoming*n,1))/np.maximum(.01,np.linalg.norm(incoming,axis=1)**3)
        power[j]=intensity
        lamp=Vector(q)
        # The step screens only visibility of the optical frame. Self-occlusion,
        # SSS and indirect illumination are evaluated in the Cycles validation.
        inspect=visible[intensity[visible]>.045]
        occ[j,inspect]=[blocked(frame,vertices[k],lamp) for k in inspect]
        if j%160==0:
            print('Traced',j,'of',len(positions),'directions',flush=True)
    target=folder/'angular.npz'
    np.savez(target,visible=ok,occlusion=occ,irradiance=power.astype('f2'),points=p,normals=n)
    write(folder/'trace.json',dict(layout=digest(folder/'spec.json'),checksum=digest(target),
       rays=len(p)*len(positions),sample_sites=len(p),visible=int(ok.sum()),meshes=[o.name for o in eyewear]))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
