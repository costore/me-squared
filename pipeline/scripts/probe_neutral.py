"""Restore the estimated rest shape in the final editable document with bound hair and lid tissue."""
from pathlib import Path
import sys,hashlib
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import CP,ROOT,read,write,digest
from scripts import scene,neutral_fit as nf
from scripts.build_skin_material import MAIN
from scripts.probe_shadow import combine
from scripts.probe_cilia import contacts
from scripts.trace_reflection import index

OPT=read(ROOT/'configs/neutral.json')
POSE='Photo expression'
ATTRIBUTE='Rest position offset'
GEO='Static face • attachments'


def points(data,field='co'):
    result=np.empty((len(data),3),'f')
    data.foreach_get(field,result.ravel())
    return result


def store(data,xyz,field='co'):
    data.foreach_set(field,np.ascontiguousarray(xyz,'f').ravel())


def quads(head):
    src=head.data
    faces=np.empty(len(src.loops),'i')
    src.loops.foreach_get('vertex_index',faces)
    if len(faces)!=4*len(src.polygons):
        raise ValueError('The fitted control surface must be quadrilateral')
    return faces.reshape(-1,4)


def intersections(xyz,q):
    tree=BVHTree.FromPolygons(xyz.tolist(),q.tolist(),epsilon=0.)
    return sum(i<j and not set(q[i]).intersection(q[j]) for i,j in tree.overlap(tree))


def spacing(eye,p):
    rows=[eye.find_nearest(Vector(v*.001)) for v in p]
    ref=np.array([list(row[0]) for row in rows])*1000.
    direction=np.array([list(row[1]) for row in rows])
    return nf.dot(p-ref,direction),direction


def seating(live,target,q):
    """Let the lid margins slide tangentially around the fitted cornea instead of lifting off it."""
    lo,hi=OPT['clearance_mm']
    corrected=target.copy()
    edges=np.r_[q[:,[0,1]],q[:,[1,2]],q[:,[2,3]],q[:,[3,0]]]
    i,j=edges.T
    degree=np.bincount(i,minlength=len(live))[:,None]
    reports={}
    for side,offset in [('R',1507),('L',3721)]:
        globe=combine([bpy.data.objects[k+side] for k in ('Sclera.','Cornea.')])
        centre=np.array(bpy.data.objects['Gaze.'+side].matrix_world)[:3,3]*1000.
        ids=np.flatnonzero(nf.norm(live-centre)<OPT['globe_radius_mm'])
        initial,_=spacing(globe,live[ids])
        moved,normal=spacing(globe,target[ids])
        fade=np.clip((hi-abs(initial))/(hi-lo),0.,1.)
        fade*=fade*(3.-2.*fade)
        shift=np.zeros_like(target)
        shift[ids]=((initial-moved)*fade)[:,None]*normal
        for iteration in range(OPT['lid_smoothing']):
            # Regularization on the cage attenuates irregular normals along the limbus.
            near=np.stack([np.bincount(i,weights=axis[j],minlength=len(shift)) for axis in shift.T],axis=1)
            shift=.62*shift+.38*near/np.maximum(1.,degree)
        size=nf.norm(shift)
        shift*=np.minimum(1.,OPT['correction_bound_mm']/np.maximum(.0001,size))[:,None]
        corrected+=shift
        margin=np.r_[offset:offset+17,offset+26:offset+40]
        gap,proposed,final=[spacing(globe,data[margin])[0] for data in (live,target,corrected)]
        stats=lambda x:np.round(np.percentile(abs(x-gap),[50,95,100]),6).tolist()
        reports[side]=dict(registered=len(ids),samples=len(margin),raw_mm=stats(proposed),
                  seated_mm=stats(final),maximum_mm=float(nf.norm(shift).max()))
    return corrected,reports


def rig(keys):
    graph=bpy.data.node_groups.new(GEO,'GeometryNodeTree')
    for direction in ('INPUT','OUTPUT'):
        graph.interface.new_socket(name='Geometry',in_out=direction,socket_type='NodeSocketGeometry')
    def add(kind,x,y):
        node=graph.nodes.new(kind)
        node.location=(x,y)
        return node
    initial=add('NodeGroupInput',-640,320)
    output=add('NodeGroupOutput',524,320)
    pos=add('GeometryNodeSetPosition',232,320)
    offset=add('GeometryNodeInputNamedAttribute',-352,94)
    offset.data_type='FLOAT_VECTOR'
    offset.inputs['Name'].default_value=ATTRIBUTE
    amount=add('ShaderNodeMath',-352,-174)
    amount.operation='SUBTRACT'
    amount.inputs[0].default_value=1.
    pin=amount.inputs[1]
    pin.default_value=1.
    driver=pin.driver_add('default_value').driver
    driver.type='AVERAGE'
    variable=driver.variables.new()
    variable.type='SINGLE_PROP'
    target=variable.targets[0]
    target.id_type='KEY'
    target.id=keys
    target.data_path=keys.key_blocks[POSE].path_from_id('value')
    strength=add('ShaderNodeVectorMath',-88,20)
    strength.operation='SCALE'
    link=graph.links.new
    link(initial.outputs['Geometry'],pos.inputs['Geometry'])
    link(offset.outputs['Attribute'],strength.inputs[0])
    link(amount.outputs[0],strength.inputs['Scale'])
    link(strength.outputs['Vector'],pos.inputs['Offset'])
    link(pos.outputs['Geometry'],output.inputs['Geometry'])
    return graph


def attachment(tree,f,live,target,p):
    roots=p[:,0]
    anchors=[tree.find_nearest(Vector(row)) for row in roots]
    triangles=f[np.array([v[2] for v in anchors])]
    anchors=np.array([list(v[0]) for v in anchors])
    new=nf.transport(p,anchors,live[triangles],target[triangles])
    return new,nf.norm(anchors-roots)


def curve_xyz(obj):
    data=obj.data
    return points(data.attributes['position'].data,'vector').reshape(len(data.curves),-1,3)


def attach(obj,graph,bind):
    if not np.allclose(obj.matrix_world,np.eye(4),atol=1.e-7) or obj.data.attributes.get(ATTRIBUTE):
        raise ValueError('Unregistered attachment '+obj.name)
    fibres=obj.type=='CURVES'
    tissue=None
    if fibres:
        old=curve_xyz(obj).astype('d')*1000.
        new,gap=bind(old)
        drift=float(np.max(abs(nf.norm(np.diff(new,axis=1))-nf.norm(np.diff(old,axis=1)))))
        if drift>1.e-5:
            raise ValueError('Hair stretch during expression transfer')
    else:
        old=points(obj.data.vertices).astype('d')[:,None]*1000.
        new,gap=bind(old)
        new[:,0],tissue=nf.tissue(old[:,0],new[:,0],quads(obj),OPT['tissue_ratio'],OPT['tissue_radius_mm'])
        drift=None
    change=new-old
    slot=obj.data.attributes.new(ATTRIBUTE,'FLOAT_VECTOR','POINT')
    store(slot.data,change.reshape(-1,3)*.001,'vector')
    modifier=obj.modifiers.new(GEO,'NODES')
    modifier.node_group=graph
    if len(obj.modifiers)>1:
        obj.modifiers.move(len(obj.modifiers)-1,0)
    obj.data.update_tag()
    return dict(count=len(old),offset_max_mm=float(nf.norm(change).max()),length_error_mm=drift,tissue=tissue,
        root_distance_mm=np.percentile(gap,[50,95,100]).tolist(),
        sha=hashlib.sha256(points(slot.data,'vector').tobytes()).hexdigest())


def align_meniscus(obj,lashes,record):
    """Limit the extent of a wet-line contact, measured on evaluated subdivision."""
    def peak():
        tree=index(obj,True)
        result=(0.,None,None)
        for j,curve in enumerate(lashes):
            p=[Vector(v) for v in curve]
            for a,b in zip(p,p[1:]):
                d=b-a
                hit=tree.ray_cast(a,d,d.length)[0]
                if hit is not None:
                    distance=(hit-p[0]).length*1000.
                    if distance>result[0]:
                        result=(distance,j,np.array(hit)*1000.)
        return result
    initial,j,hit=peak()
    if initial<=OPT['lash_limit_mm']:
        return
    root=lashes[j,0].astype('d')*1000.
    q=quads(obj)
    slot=obj.data.attributes[ATTRIBUTE]
    base=points(obj.data.vertices).astype('d')*1000.
    shift=points(slot.data,'vector').astype('d')*1000.
    distance=min(initial-OPT['recede_target_mm'],OPT['recede_limit_mm'])
    for width in OPT['recede_widths_mm']:
        trial=shift+nf.recede(base+shift,root,hit,distance,width)
        check={}
        for value in OPT['blend_checks']:
            p=base+(1.-value)*trial
            stats=nf.distortion(base,p,q)
            stats['intersections']=intersections(p,q)
            check[value]=stats
        if any(row['flips'] or row['intersections'] or row['min_area_ratio']<OPT['tissue_ratio'][0]
               or row['max_area_ratio']>OPT['tissue_ratio'][1] for row in check.values()):
            continue
        store(slot.data,trial*.001,'vector')
        obj.data.update()
        obj.data.update_tag()
        bpy.context.view_layer.update()
        final=peak()[0]
        if final<=OPT['lash_limit_mm']:
            record.update(sha=hashlib.sha256(points(slot.data,'vector').tobytes()).hexdigest(),
                          offset_max_mm=float(nf.norm(trial).max()))
            record['tissue'].update(before_contact=record['tissue']['after'],after=check[0.],
                  contact=dict(strand=j,hit_mm=hit.tolist(),before_mm=initial,after_mm=final,
                               recede_mm=distance,width_mm=width))
            print('Adjusted contact',obj.name,record['tissue']['contact'],flush=True)
            return
    raise ValueError('No safe wet-surface transfer for '+obj.name)


def geometry(head,version):
    fitted=CP/'feedback'/version
    surface=CP/'04_surface'
    with np.load(surface/'view0_level1.npz') as pack:
        posed=pack['v'].astype('d')
        q=pack['q']
    neutral=np.load(surface/'neutral_level1.npy').astype('d')
    delta=np.load(fitted/'delta.npy').astype('d')
    if not np.array_equal(q,quads(head)):
        raise ValueError('Different quad order')
    keys=head.data.shape_keys
    if len(keys.key_blocks)!=2 or keys.key_blocks[POSE].value!=1.:
        raise ValueError('Expected the selected static photograph')
    to_mm=lambda v:v@scene.BASIS.T
    live=points(keys.key_blocks[POSE].data).astype('d')*1000.
    original=points(keys.key_blocks[0].data).astype('d')*1000.
    target=nf.estimate(live,to_mm(posed),to_mm(neutral),to_mm(delta))
    return live,original,target,q,digest(fitted/'delta.npy')


def build(where):
    EDIT='digital_human.blend'
    where.mkdir(parents=True,exist_ok=True)
    source=Path(bpy.data.filepath)
    version=bpy.context.scene['version']
    head=bpy.data.objects[MAIN]
    keys=head.data.shape_keys
    live,old,linear,q,field=geometry(head,version)
    target,seats=seating(live,linear,q)
    print('Lid placement',seats,flush=True)
    report=nf.distortion(live,target,q)
    cross=intersections(target,q)
    print('Neutral geometry',report,'intersections',cross,flush=True)
    if (cross or report['flips'] or report['min_area_ratio']<OPT['area_ratio'][0]
            or report['max_area_ratio']>OPT['area_ratio'][1]):
        raise ValueError('Invalid neutral cage')
    store(head.data.vertices,target*.001)
    store(keys.key_blocks[0].data,target*.001)
    head.data.update()
    keys.update_tag()
    pose_error=float(nf.norm(points(keys.key_blocks[POSE].data).astype('d')*1000.-live).max())
    rest_error=float(nf.norm(points(keys.key_blocks[0].data).astype('d')*1000.-target).max())
    f=nf.triangles(q)
    tree=BVHTree.FromPolygons(live.tolist(),f.tolist(),all_triangles=True)
    graph=rig(keys)
    controls={}
    for obj in list(bpy.context.scene.objects):
        if obj.type=='CURVES' or obj.name.startswith(('Medial canthus.','Tear line.')):
            controls[obj.name]=attach(obj,graph,lambda p:attachment(tree,f,live,target,p))
            print('Bound',obj.name,controls[obj.name]['offset_max_mm'],flush=True)
    keys.key_blocks[POSE].value=0.
    bpy.context.view_layer.update()
    evaluated=bpy.context.evaluated_depsgraph_get()
    lashes=curve_xyz(bpy.data.objects['Eyelashes'].evaluated_get(evaluated))
    for name,record in controls.items():
        if name.startswith('Tear line.'):
            align_meniscus(bpy.data.objects[name],lashes,record)
    keys.key_blocks[POSE].value=1.
    bpy.context.view_layer.update()
    head['reference_pose']='Photo expression = 1 captures the registered pose. At 0 the fitted identity and groom remain on the estimated neutral surface.'
    info=bpy.data.texts.new('Neutral pose.txt')
    info.write('切换 Head • portrait 的 Photo expression，1 对应拍照姿态，0 对应估计的中性姿态。\n'
            '中性基形保留拟合后的脸型。眉毛、睫毛等毛发以及眼角和泪线组织通过 Geometry Nodes 跟随该参数。\n'
            '这是在同一观测下估计的第二个静态姿态。眼球方向、口腔、眼镜、光照和照片来自同一组测量。'
            '未验证其他表情或连续动画。')
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.view_layer.update()
    saved=where/EDIT
    scene.save(saved)
    neutral=where/'digital_human_neutral.blend'
    keys.key_blocks[POSE].value=0.
    bpy.context.view_layer.update()
    scene.save(neutral)
    write(where/'basis.json',dict(export=digest(saved),neutral=digest(neutral),source=digest(source),version=version,
        delta=field,distortion=report,contacts=seats,controls=controls,settings=OPT,
        restored_mm=np.percentile(nf.norm(old-linear),[50,95,100]),pose_max_error_mm=pose_error,
        basis_error_after_mm=rest_error))


def inspect(value,study):
    head=bpy.data.objects[MAIN]
    keys=head.data.shape_keys
    q=quads(head)
    live=points(keys.key_blocks[POSE].data).astype('d')*1000.
    rest=points(keys.key_blocks[0].data).astype('d')*1000.
    current=live*value+rest*(1.-value)
    stats=nf.distortion(live,current,q)
    g=bpy.context.evaluated_depsgraph_get()
    peak=0.
    movement=0.
    membranes={}
    for name,rec in study['controls'].items():
        obj=bpy.data.objects[name]
        if obj.modifiers[0].node_group.name!=GEO:
            raise ValueError('Unexpected attachment graph')
        att=points(obj.data.attributes[ATTRIBUTE].data,'vector')
        if hashlib.sha256(att.tobytes()).hexdigest()!=rec['sha']:
            raise ValueError('Modified attachment offsets')
        evaluated=obj.evaluated_get(g)
        if obj.type=='CURVES':
            reference=curve_xyz(obj)
            actual=curve_xyz(evaluated)
            predicted=reference+att.reshape(reference.shape)*(1.-value)
            peak=max(peak,float(nf.norm(actual-predicted).max()*1000.))
            movement=max(movement,float(nf.norm(actual-reference).max()*1000.))
        else:
            base=points(obj.data.vertices).astype('d')*1000.
            predicted=base+att.astype('d')*(1.-value)*1000.
            faces=quads(obj)
            change=nf.distortion(base,predicted,faces)
            change.update(intersections=intersections(predicted,faces),baseline=intersections(base,faces))
            membranes[name]=change
    lashes=curve_xyz(bpy.data.objects['Eyelashes'].evaluated_get(g))
    skin=index(head,True)
    eye=combine([o for o in bpy.data.objects if o.name.startswith(
                ('Lens.','Cornea.','Sclera.','Medial canthus.'))])
    wet=combine([o for o in bpy.data.objects if o.name.startswith('Tear line.')])
    contact=contacts(lashes,skin,eye,wet,OPT['lash_limit_mm'])
    return dict(value=value,tissue=membranes,flips=stats['flips'],crossings=intersections(current,q),
               motion_mm=movement,motion_peak_error_mm=peak,contact=contact)


if __name__=='__main__':
    where=Path(sys.argv[sys.argv.index('--')+1]).resolve()
    build(where)
