"""Recover the render-level contact frame under each eyelash without touching the original file."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scripts import lash_surface as s
from scripts.common import digest,read,write
from scripts.build_skin_material import MAIN


def vector(field,key,dims,kind='f'):
    val=np.empty((len(field),dims),kind)
    field.foreach_get(key,val.ravel())
    return val


def selected(head,roots,margin):
    mesh=head.data
    xyz=vector(mesh.vertices,'co',3)*1000.
    norm=vector(mesh.vertices,'normal',3)
    tri=vector(mesh.loop_triangles,'vertices',3,'i')
    corners=vector(mesh.loop_triangles,'loops',3,'i')
    uv=vector(mesh.uv_layers['Portrait'].data,'uv',2)
    selected=np.zeros(len(xyz),bool)
    for sign in [1,-1]:
        centre=roots[roots[:,0]*sign>0]
        lo=centre.min(0)-margin
        hi=centre.max(0)+margin
        selected|=np.all((xyz>=lo)&(xyz<=hi),axis=1)
    keep=np.any(selected[tri],axis=1)
    tri,uv=tri[keep],uv[corners[keep]]
    src=head.active_material.node_tree.nodes
    tex=src['displacement'].image
    node=src['Signed surface height']
    strength=1000.*node.inputs['Scale'].default_value
    mid=node.inputs['Midlevel'].default_value
    if (not head.matrix_world.is_identity or not tex.packed_file or tex.colorspace_settings.name!='Non-Color'
        or head.active_material.displacement_method!='DISPLACEMENT' or not node.outputs[0].is_linked):
        raise ValueError('Unknown render relief')
    w,h=tex.size
    field=np.empty((h,w,tex.channels),'f')
    tex.pixels.foreach_get(field.ravel())
    delta=strength*(s.sample(field[:,:,0],uv.reshape(-1,2))-mid)
    surface=xyz[tri]+norm[tri]*delta.reshape(-1,3,1)
    # Distinct UVs may occur inside the socket. Compare distance from every
    # contact to those vertices before accepting local derivatives.
    first=np.unique(tri.ravel(),return_index=True,return_inverse=True)
    err=np.linalg.norm(surface.reshape(-1,3)[first[1]][first[2].ravel()]-surface.reshape(-1,3),axis=-1)
    seam=np.unique(tri.ravel()[err>.003])
    # Weld any duplicate positions at the mean loop displacement for the contact estimate.
    idx=first[2].ravel()
    pooled=np.bincount(idx,weights=delta)/np.bincount(idx)
    surface=xyz[tri]+norm[tri]*pooled[idx].reshape(-1,3,1)
    return surface,uv,xyz[seam],dict(vertices=len(xyz),faces=len(mesh.polygons),region=len(tri),
             bounds=[float(delta.min()),float(delta.max())],scale=strength,seam_mm=float(err.max()))


def anatomy(plan):
    spec=read(plan)
    if (digest(__file__)!=spec['worker'] or digest(s.__file__)!=spec['math']
        or digest(bpy.data.filepath)!=spec['model'] or spec['settings']!=s.OPT):
        raise ValueError('Mismatched registration')
    head=bpy.data.objects[MAIN]
    for mod in head.modifiers:
        if mod.type=='SUBSURF':
            mod.levels=mod.render_levels
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    obj=bpy.data.objects['Eyelashes'].evaluated_get(deps)
    strands=obj.data
    p=vector(strands.attributes['position'].data,'vector',3).reshape(len(strands.curves),-1,3).astype('d')*1000.
    r=vector(strands.attributes['radius'].data,'value',1).reshape(len(strands.curves),-1).astype('d')*1000.
    if not obj.matrix_world.is_identity or p.shape[:2]!=r.shape:
        raise ValueError('Different strand transform')
    xyz,uv,seams,topology=selected(head.evaluated_get(deps),p[:,0],s.OPT['margin_mm'])
    tree=BVHTree.FromPolygons(xyz.reshape(-1,3).tolist(),np.arange(xyz.size//3).reshape(-1,3).tolist(),
                              all_triangles=True,epsilon=1.e-8)
    t,g=s.cardinal(p,s.OPT['steps'])
    _,radii=s.cardinal(r[:,:,None],s.OPT['steps'])
    arc=np.cumsum(np.linalg.norm(np.diff(g,axis=1),axis=2),axis=1)
    arc=np.c_[np.zeros(len(g)),arc]
    camera=bpy.data.objects['Portrait • eye']
    if spec['pose']!=list(map(list,camera.matrix_world)):
        raise ValueError('Sensor moved')
    proj=np.array(camera.matrix_world.inverted())
    def sensor(vertices):
        ray=vertices@proj[:3,:3].T*.001+proj[:3,3]
        if np.any(ray[...,2]>=0.):
            raise ValueError('Negative depth')
        return ray[...,:2]*np.array([1.,-1.])*camera.data.lens*4096./36./-ray[...,2:]+[2047.5,1330.5]
    entries=[]
    for i,row in enumerate(g):
        hits=[]
        for j,(u,v) in enumerate(zip(row,row[1:])):
            start=Vector(u)
            direction=Vector(v-u)
            point,normal,face,d=tree.ray_cast(start,direction,direction.length)
            if face is not None:
                res=d/direction.length
                q=np.array(point)
                uv_at,grad=s.frame(xyz[face],uv[face],q)
                dr=np.array(direction.normalized())
                h=(1.-res)*arc[i,j]+res*arc[i,j+1]
                radius=(1.-res)*radii[i,j,0]+res*radii[i,j+1,0]
                hits.append(dict(uv=uv_at,basis=grad,normal=np.array(normal),tangent=dr,
                    exit=q,contact=h,radius=radius,cosine=np.dot(dr,normal),index=j+res))
        if len(hits)!=1:
            raise ValueError(f'Expected one emergence for lash {i}, got {len(hits)}')
        entries.append(hits[0])
    data={k:np.stack([r[k] for r in entries]) for k in entries[0]}
    topology['split_vertices']=len(seams)
    if len(seams):
        dist=np.linalg.norm(data['exit'][:,None,:]-seams,axis=-1).min(axis=1)
        topology['min_contact_to_seam_mm']=float(dist.min())
        print('Split proximity',len(seams),np.percentile(dist,[0,5,50]))
        if dist.min()<.45:
            raise ValueError('UV split in the follicle area')
    data.update(p=p,r=r,arc=arc,dense=g,xy=sensor(g),exit_xy=sensor(data['exit']))
    dest=plan.parent/'contacts.npz'
    np.savez_compressed(dest,**data)
    stats=lambda a:np.percentile(a,[0,5,50,95,100],axis=0).tolist()
    result=dict(setup=digest(plan),capture=digest(dest),strands=len(entries),points=p.shape[1],
          quantiles=[0,5,50,95,100],topology=topology,
          variation={k:stats(data[k]) for k in ['contact','cosine','radius','uv','index']},
          jacobian=stats(np.linalg.svd(data['basis'],compute_uv=False)),length=stats(arc[:,-1]))
    write(plan.with_name('evidence.json'),result)


if __name__=='__main__':
    anatomy(Path(sys.argv[sys.argv.index('--')+1]))
