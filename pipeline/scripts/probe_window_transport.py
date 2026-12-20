"""Sample the saved head and frame in the original camera. Test sky visibility in Blender."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform
from scripts.common import read,write,digest
from scripts.render import GLASSES
from scripts.build_skin_material import MAIN
from scripts.trace_reflection import index,glass
from scripts.probe_shadow import combine


def head_data(obj):
    mesh=obj.data
    mesh.calc_loop_triangles()
    points=[obj.matrix_world@v.co for v in mesh.vertices]
    rot=obj.matrix_world.inverted().transposed().to_3x3()
    normals=[(rot@v.normal).normalized() for v in mesh.vertices]
    tex=mesh.uv_layers['Portrait'].data
    tri=[tuple(t.vertices) for t in mesh.loop_triangles]
    uv=[tuple(Vector((*tex[i].uv,0.)) for i in t.loops) for t in mesh.loop_triangles]
    tree=BVHTree.FromPolygons(points,tri,all_triangles=True,epsilon=1e-9)
    def surface(pos,i):
        xyz=[points[j] for j in tri[i]]
        sm=barycentric_transform(pos,*xyz,*[normals[j] for j in tri[i]]).normalized()
        return sm,list(barycentric_transform(pos,*xyz,*uv[i]))[:2]
    return tree,surface


def probe(folder):
    data=read(folder/'request.json')
    if (digest(bpy.data.filepath)!=data['model'] or data['extract']!=digest(__file__)
            or data['selection']!=digest(folder/'selection.npz')):
        raise ValueError('Unexpected pose, model or sampling grid')
    with np.load(folder/'selection.npz') as src:
        coords,directions=src['pixels'],src['rays']
    s=bpy.data.scenes['02 • Photo match']
    bpy.context.window.scene=s
    camera=s.camera
    origin=camera.matrix_world.translation.copy()
    orientation=camera.matrix_world.to_quaternion()
    graph=bpy.context.evaluated_depsgraph_get()
    w,h=data['resolution']
    mat=camera.calc_matrix_camera(graph,x=w,y=h,scale_x=1.,scale_y=1.)
    inverse=mat.inverted()
    if camera.name!='Camera • reference' or s['version']!=data['version']:
        raise ValueError('Reference registration missing')
    bpy.context.view_layer.update()
    mesh=bpy.data.objects[MAIN]
    tree,surface=head_data(mesh)
    opaque=combine([a for a in bpy.data.collections[GLASSES].objects
              if a.type=='MESH' and not a.hide_render and not a.name.startswith('Lens.')])
    lenses=[index(bpy.data.objects['Lens.'+side]) for side in 'RL']
    incoming=[Vector(v) for v in directions]
    records=[]
    alignment=[]
    delta=data['offset']
    for row,(x,y) in enumerate(coords):
        unity=Vector(((x+.5)*2/w-1.,1.-(y+.5)*2/h,.1,1.))
        p=inverse@unity
        local=p.to_3d()/p.w
        ray=orientation@local.normalized()
        if opaque.ray_cast(origin,ray,1.)[0] is not None:
            continue
        start,entry=glass(lenses[int(x>w*.5)],origin,ray)
        if start is None:
            continue
        point,_,i,dist=tree.ray_cast(start,entry)
        if point is None:
            continue
        n,uv=surface(point,i)
        if n.dot(entry)>-.34:
            continue
        probe=point+n*delta
        directions_visible=np.zeros(len(incoming),dtype=bool)
        for j in np.flatnonzero(directions@np.asarray(n)>.0):
            v=incoming[j]
            directions_visible[j]=(tree.ray_cast(probe,v,.4)[0] is None
                        and opaque.ray_cast(probe,v,.4)[0] is None)
        records.append((row,tuple(point),tuple(n),tuple(-entry),uv,directions_visible))
        reverse=mat@(camera.matrix_world.inverted()@(origin+ray*.2)).to_4d()
        alignment.append(np.linalg.norm(((np.array(reverse[:2])/reverse.w)-np.array(unity[:2]))*[w*.5,h*.5]))
    if len(records)<data['minimum'] or max(alignment)>.006:
        raise ValueError('Unverified projected receivers '+str((len(records),max(alignment))))
    keep,position,normal,view,uv,vis=zip(*records)
    filename=folder/'visibility.npz'
    np.savez(filename,keep=keep,position=position,normal=normal,sight=view,uv=uv,
             visible=np.packbits(vis,axis=1))
    info=dict(count=len(keep),directions=len(incoming),model=data['model'],points=len(coords),
            mesh=mesh.name,polygons=len(mesh.data.polygons),sha=digest(filename),
            max_projection_error_px=max(alignment),request=digest(folder/'request.json'))
    write(folder/'traced.json',info)
    print('Checked incident directions',info,flush=True)


if __name__=='__main__':
    probe(Path(sys.argv[sys.argv.index('--')+1]))
