"""Locate the first pigment surface along a ray refracted through the saved cornea."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scripts import probe_glass,trace_reflection as trace
from scripts.common import digest,write,read


def run(doc):
    spec=read(doc)
    if (spec['worker']!=digest(__file__) or digest(bpy.data.filepath)!=spec['model'] or
          spec['optic']!=digest(probe_glass.__file__) or spec['refraction']!=digest(trace.__file__)):
        raise ValueError('Unregistered model or ray code')
    opt=spec['options']
    camera=bpy.data.objects[spec['pose']['eye']]
    s=bpy.context.scene
    if (s.get('version')!=spec['pose']['version'] or camera.name!='Portrait • eye' or
        spec['pose']['camera_matrix']!=list(map(list,camera.matrix_world))
        or camera.data.lens!=spec['pose']['lens_mm'] or camera.data.dof.focus_distance!=spec['pose']['focus_m']):
        raise ValueError('Different lens or camera matrix')
    head=bpy.data.objects[trace.MAIN]
    skull=BVHTree.FromObject(head,bpy.context.evaluated_depsgraph_get()) if head.matrix_world.is_identity else trace.index(head,True)
    optic=probe_glass.Optic(bpy.data.objects['Cornea.R'])
    iris=trace.index(bpy.data.objects['Iris.R'])
    pupil=trace.index(bpy.data.objects['Pupil.R'])
    origin=camera.matrix_world.translation
    rot=camera.matrix_world.to_quaternion()
    axis,up,forward=[rot@Vector(t) for t in [(1.,0.,0.),(0.,1.,0.),(0.,0.,-1.)]]
    w,h=opt['sensor']
    x0,y0,x1,y1=opt['box']
    unit=36./(w*camera.data.lens)
    out=np.zeros((y1-y0,x1-x0),dtype=np.uint8)
    for j in range(y0,y1):
        v=forward-up*(unit*(j+.5-.5*h))
        for i in range(x0,x1):
            ray=(v+axis*(unit*(i+.5-.5*w))).normalized()
            contact=optic.hit(origin,ray)
            if contact is None:
                continue
            start,n,d=contact
            if skull.ray_cast(origin,ray,max(0.,d-.00001))[0] is not None:
                continue
            onward=trace.refract(ray,n,1./opt['ior'])
            if onward is None:
                continue
            a=iris.ray_cast(start,onward,.009)[-1]
            b=pupil.ray_cast(start,onward,.009)[-1]
            if b is not None and (a is None or b<a):
                out[j-y0,i-x0]=2
            elif a is not None:
                out[j-y0,i-x0]=1
    if (any(np.count_nonzero(out==k)<1500 for k in (1,2)) or
          out[[0,-1],:].any() or out[:,[0,-1]].any()):
        raise ValueError('Clipped or empty refraction map '+str(np.bincount(out.ravel())))
    path=doc.parent/'classification.npy'
    np.save(path,out)
    record=dict(spec=digest(doc),image=digest(path),counts=np.bincount(out.ravel()).tolist(),box=opt['box'])
    write(doc.parent/'record.json',record)
    print('Registered surfaces',record)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
