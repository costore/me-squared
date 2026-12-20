"""Trace the first real scleral, iris and pupil intersections through the optical cap."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scripts import trace_reflection as trace,probe_glass
from scripts.common import digest,read,write


def run(doc):
    plan=read(doc)
    if (plan['worker']!=digest(__file__) or plan['optic']!=digest(probe_glass.__file__)
           or plan['model']!=digest(bpy.data.filepath) or plan['refraction']!=digest(trace.__file__)):
        raise ValueError('Different optical registration')
    x,y,r,t=plan['box']
    w,h=plan['sensor']
    cam=bpy.data.objects['Portrait • eye']
    origin=cam.matrix_world.translation
    up=cam.matrix_world.to_quaternion()
    if list(map(list,cam.matrix_world))!=plan['camera'] or cam.data.lens!=plan['lens']:
        raise ValueError('Changed framing')
    unit=36./(w*plan['lens'])
    head=bpy.data.objects[trace.MAIN]
    if not head.matrix_world.is_identity:
        raise ValueError('Different face space')
    cover=BVHTree.FromObject(head,bpy.context.evaluated_depsgraph_get())
    surface=lambda name:bpy.data.objects[name+'.R']
    cap=probe_glass.Optic(surface('Cornea'))
    white=trace.index(surface('Sclera'),True)
    iris=trace.index(surface('Iris'),True)
    pupil=trace.index(surface('Pupil'),True)
    inv=surface('Sclera').matrix_world.inverted()
    region=np.zeros((t-y,r-x),'u1')
    radius=np.zeros(region.shape,'f')
    for j in range(y,t):
        for i in range(x,r):
            v=up@Vector(((i+.5-.5*w)*unit,-(j+.5-.5*h)*unit,-1.)).normalized()
            hit=cap.hit(origin,v)
            outer=white.ray_cast(origin,v)
            if hit is None and outer[0] is None:
                continue
            direct=hit is None or (outer[0] is not None and outer[3]<hit[2])
            dist=outer[3] if direct else hit[2]
            if cover.ray_cast(origin,v,max(0.,dist-1.e-5))[0] is not None:
                continue
            if direct:
                classification,position=4,outer[0]
            else:
                vect=trace.refract(v,hit[1],1./plan['ior'])
                if vect is None:
                    continue
                impacts=[(idx+1,g.ray_cast(hit[0],vect,.007)) for idx,g in enumerate([iris,pupil,white])]
                valid=[(res[3],k,res[0]) for k,res in impacts if res[0] is not None]
                if not valid:
                    region[j-y,i-x]=5
                    continue
                _,classification,position=min(valid)
            region[j-y,i-x]=classification
            spot=inv@position
            radius[j-y,i-x]=1000.*(spot.x*spot.x+spot.y*spot.y)**.5
    file=doc.with_name('interfaces.npz')
    np.savez(file,region=region,radius=radius)
    sizes={}
    for name in ['Iris','Cornea','Pupil','Sclera']:
        item=surface(name)
        q=np.array([v.co for v in item.data.vertices])*1000.
        sizes[name]=dict(extent=np.ptp(q,axis=0).tolist(),
            edge_r_mm=float(np.hypot(*q[0,:2])),anterior=float(np.max(q[:,2])),vertices=len(q))
    write(doc.with_name('surfaces.json'),dict(source=digest(doc),sha=digest(file),
       counts=np.bincount(region.ravel(),minlength=6).tolist(),geometry=sizes))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
