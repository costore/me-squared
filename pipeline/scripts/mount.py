"""Postauricular fit checked on the actual tessellated frame and displaced sculpt."""
import numpy as np
from .common import CP,ROOT,read,write,digest

OPT=read(ROOT/'configs/mount.json')
STUDY=CP/'35_frame_mount'


def crop(v,q,query,margin=.002,chunk=196608):
    low=query.min(axis=0)-margin
    high=query.max(axis=0)+margin
    # Retain any potential triangle: testing only the corners against the
    # other box would silently drop long faces spanning the entire object.
    overlap=np.ones(len(v),dtype='u1')*63
    for i in range(3):
        overlap^=np.uint8(1<<i)*(v[:,i]>=low[i])
        overlap^=np.uint8(8<<i)*(v[:,i]<=high[i])
    selected=[]
    for i in range(0,len(q),chunk):
        a=q[i:i+chunk]
        outside=np.bitwise_and.reduce(overlap[a],axis=1)
        selected.append(a[outside==0])
    faces=np.concatenate(selected)
    if not len(faces):
        return v[:0],np.zeros((0,3),'i')
    ids,remap=np.unique(faces,return_inverse=True)
    remap=remap.reshape(faces.shape)
    tri=np.stack([remap[:,[0,1,2]],remap[:,[0,2,3]]],axis=1).reshape(-1,3)
    return v[ids],tri.astype('i')


def protected(before,after,limit,opt=OPT):
    delta=after['landmarks']['mean_px']['median']-before['landmarks']['mean_px']['median']
    return (min(before['pairs'],after['pairs'])>=opt['minimum_pairs'] and delta<limit and
            after['identity']['median']>=before['identity']['median']-opt['identity_tolerance'])


def valid(before,after,upper):
    ends=['Earpiece.R','Earpiece.L']
    if set(before)!=set(after) or not all(k in before for k in ends):
        return False
    if not any(before[k]['crossings']>0 for k in ends):
        return False
    return (all(row['crossings']==0 and row['min_gap_mm']>0. for row in after.values()) and
            all(after[k]['min_gap_mm']<upper for k in ends))


def inspect(parent,folder,opt=OPT):
    from .anchor import Contact
    cfg=read(parent/'params.json')
    source=CP/cfg['material']['bake_dir']
    folder.mkdir(exist_ok=True,parents=True)
    scene=parent/'portrait.blend'
    calibration=folder/'check.json'
    args=dict(scene=digest(scene),bake_dir=cfg['material']['bake_dir'],surface=digest(source/'portrait_sculpt.npy'),
              safety_mm=opt['safety_mm'],code=digest(ROOT/'scripts/probe_mount.py'))
    if calibration.is_file() and read(calibration)!=args:
        raise ValueError('Physical frame changed')
    write(calibration,args)
    path=folder/'bvh.json'
    if not path.is_file():
        # Geometry extraction calls no GPU operations. Avoid queuing it as a HIP render.
        from .assembly import headless
        headless('Inspect optical frame',scene,['scripts/probe_mount.py'],folder/'capture.log',args=(folder,))
    data=read(path)
    parts=folder/'evaluated.npz'
    if data['inputs']!=digest(calibration) or data['mesh']!=digest(parts):
        raise ValueError('Unregistered frame assessment')
    result=data['surfaces']
    if len(result)<12:
        raise ValueError('Incomplete optical frame')
    skin=Contact.surface(source)
    with np.load(parts) as store:
        for key,record in result.items():
            p,t=store[key],store[key+'/tri']
            centers=p[t].mean(1)
            locations=np.concatenate([p,centers])
            distances=skin.distance(locations)[0]
            record.update(min_gap_mm=distances.min(),witness_mm=locations[np.argmin(distances)],
                       negative_samples=int((distances<0.).sum()),samples=len(distances))
    write(folder/'contact.json',data)
    return data


def connected(joints):
    for side in 'RL':
        for a,b,contact in [('Eyewire','Lens',True),('Eyewire','Hinge',True),('Hinge','Temple',True),
                ('Temple','Earpiece',True),('Nose rest','Pad socket',True),
                ('Earpiece','Lens',False),('Lens','Pad arm',False)]:
            key=f'{a}.{side} | {b}.{side}'
            if key not in joints or (joints[key]>0)!=contact:
                return False
    return True


def proposal(parent,folder,cfg,view):
    """Repair the measured frame-to-sculpt intersections. Hold the hinge joint, verify the entire frame against the displaced skin and check reprojection under 17 paired detector transforms."""
    from .anchor import Contact
    from . import ear_hook
    settings=dict(ear_hook.OPT,sectors=OPT['sectors'],gap_mm=OPT['gap_mm'],smoothing=OPT['smoothing'])
    skin=Contact.surface(CP/cfg['material']['bake_dir'])
    records={}
    parts={}
    with np.load(parent/'optics.npz') as data:
        for i,side in enumerate('RL'):
            path=data['temples'][i,86:]
            solution,stats=ear_hook.seat(skin,path,settings)
            if (stats['after_mm']<=0. or stats['max_move_mm']>settings['displacement_mm']
               or stats['max_step_change_mm']>settings['step_mm'] or stats['volume_mm3']<=0.):
                raise ear_hook.InvalidContact('The support solution cannot be fitted safely')
            records[side]=stats
            parts[side]=ear_hook.wrap(solution,settings['sectors'],cap=True)
    out=folder/'tips.npz'
    np.savez_compressed(out,**parts)
    cfg['quality']=OPT['samples']
    cfg['optical_scene'].setdefault('detailed',{})['tips']=dict(file=out.relative_to(CP).as_posix(),sha=digest(out))
    return dict(geometry=records,settings=settings,reference=read(STUDY/'source/contact.json')['surfaces'])


def criterion(parent,folder,before,after):
    from . import stability,ear_hook
    initial=read(STUDY/'source/contact.json')
    revised=inspect(folder,STUDY/'adjusted')
    fit=valid(initial['surfaces'],revised['surfaces'],ear_hook.OPT['max_retained_gap_mm'])
    contact=connected(revised['joints'])
    paths={key:base/'matched.png' for key,base in [('before',parent),('after',folder)]}
    result=stability.compare(paths,STUDY/'stability')['runs']
    first,last=result['before'],result['after']
    tolerance=ear_hook.OPT['max_projection_motion_px']
    stable=protected(first,last,tolerance)
    return bool(fit and stable and contact),dict(fit=fit,stable=stable,contact_verified=contact,
            threshold_px=tolerance,parts=revised['surfaces'],adjacent=revised['joints'],
            cosine=[r['identity']['median'] for r in [first,last]],
            projection_px=[r['landmarks']['mean_px']['median'] for r in [first,last]])


def main():
    import sys
    from .feedback import WORK
    from .surface_pass import search
    from .ear_hook import InvalidContact
    parent=WORK/read(WORK/'lash_origin.json')['best']
    cfg=read(parent/'params.json')
    reason=''
    if not (parent/'optics.npz').exists() or not cfg.get('glasses',{}).get('precision'):
        reason='No calibrated optical frame to inspect'
    else:
        data=inspect(parent,STUDY/'source')
        if not any(data['surfaces']['Earpiece.'+side]['crossings'] for side in 'RL'):
            reason='No temple-to-skin crossing found on the actual sculpt'
    write(STUDY/'assessment.json',dict(source=parent.name,skipped=reason))
    search(sys.modules[__name__],'lash_origin','mount','p127_support',
           'left90 right90 left45 right45 front back',reason,errors=(InvalidContact,))


if __name__=='__main__':
    main()
