"""A subpixel skin outline below the temples, independent of the projected ends of dark hairs."""
import numpy as np
from .common import CP,ROOT,read,write,digest
WORK=CP/'feedback'


def ease(x):
    a=np.clip(x,0.,1.)
    return a*a*(3.-2.*a)


def observe(colour,d):
    """Estimate crossover in chromaticity. Achromatic extinction should not move a skin edge."""
    from scipy.ndimage import gaussian_filter1d
    raw=(colour[:,:,0]-colour[:,:,2])/np.maximum(.087,np.sum(colour,axis=2))
    field=gaussian_filter1d(raw,.99/(d[1]-d[0]),axis=1,mode='nearest')
    exterior=np.median(field[:,d>14],axis=1)
    skin=np.median(field[:,d<-12],axis=1)
    delta=skin-exterior
    sign=(field-exterior[:,None])/np.maximum(.028,delta[:,None])-.5
    slope=sign[:,:-1]-sign[:,1:]
    crosses=(sign[:,:-1]>=0.)&(sign[:,1:]<=0.)
    weight=ease((delta-.034)/.105)
    response=crosses*slope*np.exp(-(d[None,:-1]/7.8)**4)
    best=np.argmax(response,axis=1)
    y=np.arange(len(best))
    fraction=sign[y,best]/np.maximum(.00001,slope[y,best])
    shift=d[best]+np.clip(fraction,0.,1.)*(d[1]-d[0])
    signal=np.max(response,axis=1)/(d[1]-d[0])
    background=np.std(raw[:,d>14],axis=1)
    weight*=ease(signal/.12)*ease((.048-background)/.035)
    return np.where(weight>.001,shift,0.),weight


def curve(offset,w,hold):
    from scipy.interpolate import CubicSpline
    t=np.linspace(0.,1.,len(offset))
    u=np.linspace(0.,1.,13)
    basis=CubicSpline(u,np.eye(len(u)),bc_type='natural')(t)
    q=np.zeros(len(u))
    reg=np.diff(np.eye(len(q)),n=2,axis=0)
    for _ in range(9):
        residual=offset-basis@q
        prob=w*(~hold)/np.hypot(1.,residual/.78)
        lhs=basis.T@(basis*prob[:,None])+reg.T@reg*3.+np.eye(len(q))*.13
        q=np.linalg.solve(lhs,basis.T@(offset*prob))
    return (basis@q)*ease(np.minimum(t,1.-t)/.079)


def delta(points,cam,data):
    """Keep orientation, vertical position, depth, central identity features and symmetry bias unchanged."""
    p=np.asarray(points,float)
    move=np.zeros_like(p)
    for e in data:
        s=e['side']
        x,y,z=p.T
        k=(x*s>43.)&(z>4.)&(z<91.)&(y<23.)&(y>-78.)
        a=p[k]
        if not len(a):
            continue
        depth=cam.depth(a)
        f=cam.project(a)
        shift=np.interp(f[:,1],e['y'],e['offset'],left=0.,right=0.)
        external=ease((s*a[:,0]-43.)/19.)*ease((a[:,2]-4.)/28.)*ease((91.-a[:,2])/21.)
        distance=external*np.clip(shift,-5.3,5.3)*depth/cam.f
        move[k]=np.outer(distance*s,cam.r[0])
    return move


def layout(view):
    from scipy.interpolate import PchipInterpolator
    boundary=np.asarray(view['ann']['outline'])
    pts=view['pts']
    px=view['row']['face_width_px']/710.
    mid=pts[13,0]
    y=np.arange(round(pts[5,1]-18.*px),round(pts[13,1]+99.*px),dtype=float)
    d=np.arange(-23.,23.5,.5)
    hold=np.arange(len(y))//int(max(4,10*px))%5==2
    groups=[]
    for sign in [-1,1]:
        p=boundary[((boundary[:,0]-mid)*sign>0.)&(boundary[:,1]>y[0]-163.*px)]
        p=p[np.argsort(p[:,1])]
        x=PchipInterpolator(p[:,1],p[:,0])(y)
        coords=np.stack([x[:,None]+sign*px*d,np.broadcast_to(y[:,None],(len(y),len(d)))],axis=2)
        groups.append(dict(side=sign,y=y,x=x,d=d,coords=coords,scale=px,held=hold))
    return groups


def estimate(parent,view):
    from .feedback import load_rgb
    from .raster import sample
    photo=view['rgb'].astype('f')/255.
    rendered=load_rgb(parent/'matched.png',photo.shape[1::-1])
    records=[]
    for g in layout(view):
        def inspect(image):
            return observe(sample(image,g['coords']),g['d'])
        goal,a=inspect(photo)
        actual,b=inspect(rendered)
        w=a*b
        err=goal-actual
        offset=curve(err,w,g['held'])
        def report(mask):
            return [float(np.average(abs(z[mask]),weights=w[mask])) for z in [err,err-offset]]
        records.append(dict(side=g['side'],y=g['y'],goal=goal,start=actual,confidence=w,
            fit=report(~g['held']),held=report(g['held']),offset=offset*g['scale']))
    return records


OPT=read(ROOT/'configs/cheek-silhouette.json')


class UncertainEdge(ValueError):
    pass


def qualified(profiles,opt=OPT):
    e=opt['estimation']
    return bool(len(profiles)==2 and [s['side'] for s in profiles]==[-1,1] and all(
        np.mean(row['confidence'])>e['consensus'] and
        min(row[k][0] for k in ('fit','held'))>e['minimum_pixels'] and
        all(row[k][1]<row[k][0]*e['residual_ratio'] for k in ('fit','held')) and
        np.max(abs(np.diff(row['offset'])/np.diff(row['y'])))<e['maximum_slope'] and
        np.max(abs(row['offset']))<e['observed_range_px'] for row in profiles))


def normalized(parent,view,opt=OPT):
    from .camera import Camera
    from .generate_textures import load_level
    from .bake import check_normals
    profiles=estimate(parent,view)
    if not qualified(profiles,opt):
        raise UncertainEdge('Insufficient skin-to-background contrast on both sides of the cheek')
    rest,_,cells,_=load_level(0,1)
    old=rest+np.load(parent/'delta.npy')
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    motion=delta(old,cam,profiles)*opt['geometry']['fraction']
    peak=np.linalg.norm(motion,axis=1).max()
    target=(old+motion).astype('f')
    if peak>opt['geometry']['motion_mm'] or check_normals(old,target,cells):
        raise UncertainEdge('A cheek update would invalidate the existing cage')
    return profiles,cam,rest,target


def registration(parent,folder,view,opt=OPT):
    from .registered_variant import apply
    from .transfer_relief import verify
    from .anchor import Contact,seat
    from .lash_fit import revise
    from .polish import candidate
    from .coverage import read_hair
    folder,cfg=candidate(parent,folder.name)
    profiles,cam,base,target=normalized(parent,view,opt)
    old=CP/cfg['material']['bake_dir']
    record=apply(parent,folder,cfg,base,target)
    high=CP/cfg['material']['bake_dir']
    inherited=verify(old,high,folder/'delta.npy')
    contact=Contact.surface(high)
    contract=read(ROOT/'configs/anchor.json')
    def relocate(key,p,r):
        move=delta(p[:,0],cam,profiles)*opt['geometry']['fraction']
        # Only re-seat strands in the modified band including the transition.
        changed=np.linalg.norm(move,axis=1)>1.e-5
        if not np.any(changed):
            return p,r,None
        guess=p[changed]+move[changed,None,:].astype('f')
        result,proof=seat(guess,contact,*contract[key],contract['repeat']+3)
        if proof['after']['unattached'] or proof['after']['submerged_tips']:
            raise UncertainEdge('Cannot attach all transported '+key+' roots')
        proof.update(reseated=changed.sum(),motion=np.linalg.norm(result-p[changed],axis=2).max())
        p[changed]=result
        return p,r,proof
    hair=revise(parent,folder,cfg,relocate)
    evidence=dict(parent=parent.name,profiles=profiles,parameters=opt,registration=record,heights=inherited,
               groom=hair,material=cfg['material'],hair_variant=cfg['hair_variant'],groom_params=cfg['groom'],
               source=digest(parent/'portrait.blend'),delta=digest(folder/'delta.npy'))
    write(folder/'boundary.json',evidence)
    return evidence


def install(folder,spec):
    import bpy
    from . import scene
    from .build_skin_material import MAIN
    from .sculpt_surface import intersections
    head=bpy.data.objects[MAIN]
    high=CP/spec['high']
    if read(high/'topology.json')['delta_sha']!=digest(folder/'delta.npy'):
        raise ValueError('Moved registered surface')
    keys=head.data.shape_keys
    pose=keys.key_blocks['Photo expression']
    rest=keys.key_blocks[0]
    if pose.value!=1. or len(keys.key_blocks)!=2:
        raise ValueError('Unexpected head basis')
    v=np.load(CP/'04_surface/view0_level1.npz')['v']
    shift=np.load(folder/'delta.npy')
    prev=np.load(WORK/spec['parent']/'delta.npy')
    diff=scene.world(shift-prev).astype('f').ravel()
    def values(points):
        a=np.empty(3*len(points),'f')
        points.foreach_get('co',a)
        return a
    current=values(pose.data)
    fit=(scene.world(v).astype('f')+scene.world(prev).astype('f')).ravel()
    if np.max(abs(current-fit))>.000002:
        raise ValueError('Pose is not registered to the baked shape')
    neutral=values(rest.data)+diff
    head.data.vertices.foreach_set('co',neutral)
    rest.data.foreach_set('co',neutral)
    pose.data.foreach_set('co',(scene.world(v).astype('f')+scene.world(shift).astype('f')).ravel())
    head.data.update()
    keys.update_tag()
    maps=bpy.data.materials['Dermis • physical skin'].node_tree.nodes
    for name in ('normal','displacement'):
        node=maps[name]
        old=node.image
        node.image=bpy.data.images.load(str(high/'baked'/(name+'.png')),check_existing=False)
        node.image.colorspace_settings.name='Non-Color'
        if not old.users:
            bpy.data.images.remove(old)
    hair_count={}
    for obj in bpy.data.objects:
        if obj.type!='CURVES' or obj.get('region') not in ('beard','vellus'):
            continue
        key=obj['region']
        with np.load(CP/spec['strands']/(key+'.npz')) as data:
            p=data['positions']
        attr=obj.data.attributes['position'].data
        if p.shape[0]*p.shape[1]!=len(attr):
            raise ValueError('Changed strand topology in cheek correction')
        attr.foreach_set('vector',np.ascontiguousarray(scene.world(p),'f').ravel())
        obj.data.update_tag()
        hair_count[key]=len(p)
    if set(hair_count)!={'beard','vellus'}:
        raise ValueError('Missing cheek fibres')
    bpy.context.view_layer.update()
    check=intersections(head)
    if check['non_neighbor_intersections']:
        raise ValueError('Unexpected cage intersections')
    head['lateral_fit']='Independent chromatic silhouette below the ears. Depth and facial expression unchanged.'
    write(folder/'lateral.json',dict(cage=check,fibres=hair_count,neutral_max_mm=np.linalg.norm(diff.reshape(-1,3),axis=1).max()*1000.))


def proposal(parent,folder,cfg,view):
    """Measure a pigment transition independent of dark whisker length. Transfer the two independent fitted offsets into both shape keys. Reconstruct the dense Catmull-Clark surface, rebake both detail maps, verify retained heights and re-seat the local fibres."""
    evidence=registration(parent,folder,view)
    cfg['material']=evidence['material']
    cfg['groom']=evidence['groom_params']
    cfg['hair_variant']=evidence['hair_variant']
    spec=dict(high=cfg['material']['bake_dir'],parent=parent.name,strands=cfg['hair_variant'])
    cfg['native']=dict(cheeks=spec)
    return dict(parameters=spec,estimate=digest(folder/'boundary.json'),settings=OPT,
        movement=evidence['registration']['change'],map_provenance=evidence['heights'],
        calibration='A single visible outline constrains transverse position only. Camera depth retained.')


def criterion(parent,folder,before,after):
    from .mount import inspect,connected
    from .analyze_photos import selected
    from .complexion import consistency
    src=selected()[0]
    A=estimate(parent,src)
    B=estimate(folder,src)
    check=read(folder/'lateral.json')
    mount={}
    if (folder/'optics.npz').exists():
        audit=inspect(folder,folder/'mount')
        objects=audit['surfaces']
        mount=dict(parts=len(objects),triangles=sum(w['crossings'] for w in objects.values()),
            nearest_mm=min(w['min_gap_mm'] for w in objects.values()),welds=connected(audit['joints']))
    frames=not mount or (mount['welds'] and not mount['triangles'] and mount['nearest_mm']>0.)
    v=OPT['verification']
    summary=[]
    for a,b in zip(A,B,strict=True):
        summary.append(dict(previous={f:a[f][0] for f in ['fit','held']},current={f:b[f][0] for f in ['fit','held']},
                    confidence=[a['confidence'].mean(),b['confidence'].mean()]))
    valid=all(s['current'][mode]<s['previous'][mode]*v[mode] and
              s['confidence'][1]>v['baseline']*s['confidence'][0] for s in summary for mode in ['fit','held'])
    m=consistency(parent,folder,before,after,['cheek_left','cheek_right','head'])
    ok=(valid and frames and check['neutral_max_mm']<OPT['geometry']['max_neutral_mm']
        and m['dino'][1]<m['dino'][0]*v['dino']
        and m['aligned'][1]>m['aligned'][0]-v['aligned']
        and np.all(m['regional'][1,:2]<m['regional'][0,:2]*v['cheeks'])
        and np.all(m['delta_e'][1,:2]<m['delta_e'][0,:2]+v['color']))
    return bool(ok),dict(outline=summary,geometry=check,glasses=mount,**m)


def main():
    from .revision import search
    from .analyze_photos import selected
    view=selected()[0]
    ready='outline' in view['ann']
    search('aperture_colour','cheek_silhouette','p150_malar',proposal,criterion,
          'front bare_face face left45 right45 left90 right90',
          '' if ready else 'No supported lateral contour',errors=(UncertainEdge,))


if __name__=='__main__':
    main()
