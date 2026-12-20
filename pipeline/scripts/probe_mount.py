"""Extract the evaluated optical parts and count real triangle contacts in model mm."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from mathutils.bvhtree import BVHTree
import numpy as np
from scripts import scene,mount
from scripts.common import read,write,digest,CP


def world_mesh(obj,graph):
    evaluated=obj.evaluated_get(graph)
    m=evaluated.data
    points=np.empty(len(m.vertices)*3,'f')
    m.vertices.foreach_get('co',points)
    world=np.asarray(evaluated.matrix_world)
    result=(points.reshape(-1,3)@world[:3,:3].T+world[:3,3])@scene.BASIS*1000.
    m.calc_loop_triangles()
    triangles=np.empty(len(m.loop_triangles)*3,'i')
    m.loop_triangles.foreach_get('vertices',triangles)
    return result,triangles.reshape(-1,3)


def index(points,triangles):
    return BVHTree.FromPolygons(points.tolist(),triangles.tolist(),all_triangles=True)


def run(folder):
    check=folder/'check.json'
    spec=read(check)
    high=CP/spec['bake_dir']
    if digest(bpy.data.filepath)!=spec['scene'] or digest(high/'portrait_sculpt.npy')!=spec['surface']:
        raise ValueError('Unexpected seat geometry')
    v=np.load(high/'portrait_sculpt.npy',mmap_mode='r')
    with np.load(high/'registered.npz') as data:
        q=data['q']
    graph=bpy.context.evaluated_depsgraph_get()
    items={}
    report={}
    optical={}
    for obj in bpy.data.collections['05 • Spectacles'].all_objects:
        if obj.type!='MESH' or obj.hide_render:
            continue
        p,tri=world_mesh(obj,graph)
        name=obj.name
        items[name]=p
        items[name+'/tri']=tri
        a,b=mount.crop(v,q,p,margin=spec['safety_mm'])
        optical[name]=index(p,tri)
        intersections=optical[name].overlap(index(a,b)) if len(b) else []
        report[name]=dict(crossings=len(intersections),region_triangles=len(b),part_triangles=len(tri),
                          examples=intersections[:6])
        print(name,len(b),len(intersections),flush=True)
    joints={}
    for side in 'RL':
        for a,b in [('Eyewire','Lens'),('Eyewire','Hinge'),('Hinge','Temple'),('Temple','Earpiece'),
                    ('Nose rest','Pad socket'),('Earpiece','Lens'),('Lens','Pad arm')]:
            names=[k+'.'+side for k in [a,b]]
            if all(k in optical for k in names):
                joints[' | '.join(names)]=len(optical[names[0]].overlap(optical[names[1]]))
    file=folder/'evaluated.npz'
    tmp=file.with_suffix('.partial.npz')
    np.savez(tmp,**items)
    tmp.replace(file)
    write(folder/'bvh.json',dict(inputs=digest(check),surfaces=report,mesh=digest(file),joints=joints))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
