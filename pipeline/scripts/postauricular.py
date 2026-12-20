"""Seat the two acetate tips with contact normals sampled on the correct sheet."""
import numpy as np
from . import ear_hook,mount
from .surface_contact import Surface
from .common import CP,ROOT,read,write,digest
from .feedback import WORK

OPT=mount.OPT
BASE=CP/'37_support'


def verify_physical(before,after,limit):
    return mount.valid(before,after,limit)


def endpoints(skin,p):
    q,n=skin.distance(p[:,[0,-1]],k=3)
    return dict(total=len(p),unattached=int((q[:,0]>0.).sum()),tips_under=int((q[:,1]<0.).sum()),
                root_max_mm=float(q[:,0].max()),tip_min_mm=float(q[:,1].min()))


def check_guides(subject,skin,folder):
    from .coverage import read_hair
    cfg=read(subject/'params.json')
    origin=CP/cfg.get('hair_variant','07_groom')
    path=folder/'endpoints.json'
    sha=digest(subject/'params.json')
    records=read(path) if path.is_file() and read(path)['scene']==sha else dict(scene=sha,parts={})
    for part in read(origin/'groom.json'):
        if part not in records['parts']:
            records['parts'][part]=endpoints(skin,read_hair(subject,part)[0])
            write(path,records)
    return records['parts']


def validate_assembly(parent,folder,skin=None,opt=OPT):
    """Exact Blender BVH face pairs plus signed gaps on vertices and triangle centres."""
    from .assembly import headless
    cfg=read(parent/'params.json')
    high=CP/cfg['material']['bake_dir']
    folder.mkdir(exist_ok=True,parents=True)
    source=parent/'portrait.blend'
    meta=folder/'check.json'
    key=dict(scene=digest(source),bake_dir=cfg['material']['bake_dir'],surface=digest(high/'portrait_sculpt.npy'),
             safety_mm=opt['safety_mm'],code=digest(ROOT/'scripts/probe_mount.py'))
    if meta.exists() and read(meta)!=key:
        raise ValueError('Recheck frame after changing the support')
    write(meta,key)
    if not (folder/'bvh.json').is_file():
        headless('Evaluate the spectacle frame',source,['scripts/probe_mount.py'],folder/'probe.log',args=(folder,))
    data=read(folder/'bvh.json')
    store=folder/'evaluated.npz'
    if data['inputs']!=digest(meta) or data['mesh']!=digest(store):
        raise ValueError('Incorrect BVH reference')
    progress=folder/'distances.json'
    if progress.exists() and read(progress)['mesh']==data['mesh']:
        data=read(progress)
    if skin is None:
        skin=Surface.surface(high)
    with np.load(store) as values:
        for key,info in data['surfaces'].items():
            if 'min_gap_mm' in info:
                continue
            points=values[key]
            centres=points[values[key+'/tri']].mean(1)
            samples=np.concatenate([points,centres])
            distances=skin.distance(samples,k=3)[0]
            info.update(min_gap_mm=distances.min(),witness_mm=samples[np.argmin(distances)],
                    negative_samples=int((distances<0.).sum()),samples=len(samples))
            write(progress,data)
    return data


def inspect(parent):
    cfg=read(parent/'params.json')
    folder=BASE/'initial'
    skin=Surface.surface(CP/cfg['material']['bake_dir'])
    guides=check_guides(parent,skin,folder)
    dest=BASE/'check.json'
    version=dict(parent=parent.name,curves=guides)
    if not (parent/'optics.npz').exists() or not cfg.get('glasses',{}).get('precision'):
        reason='No calibrated optical frame'
    else:
        initial=validate_assembly(parent,folder,skin)
        version['frame']=initial['surfaces']
        reason='' if any(initial['surfaces']['Earpiece.'+side]['crossings'] for side in 'RL') else 'Already clear'
    write(dest,dict(version,skipped=reason))
    return reason


def proposal(parent,folder,cfg,view):
    """Resolve competing surfaces behind the ears. Use a signed distance along the normal of the closest triangle. Lock the hinges and recheck actual intersecting triangle pairs, support gap and image reprojection."""
    skin=Surface.surface(CP/cfg['material']['bake_dir'])
    settings=dict(ear_hook.OPT,sectors=OPT['sectors'],gap_mm=OPT['gap_mm'],smoothing=OPT['smoothing'])
    parts,records={},{}
    with np.load(parent/'optics.npz') as data:
        for i,side in enumerate('RL'):
            original=data['temples'][i,86:]
            path,stats=ear_hook.seat(skin,original,settings)
            if (stats['after_mm']<=0. or stats['max_move_mm']>settings['displacement_mm']
               or stats['max_step_change_mm']>settings['step_mm'] or stats['volume_mm3']<=0.
               or not np.array_equal(path[:4],original[:4])):
                raise ear_hook.InvalidContact('Unsafe deformed earpiece')
            parts[side]=ear_hook.wrap(path,settings['sectors'],cap=True)
            records[side]=stats
    target=folder/'tips.npz'
    np.savez_compressed(target,**parts)
    cfg['quality']=OPT['samples']
    cfg['optical_scene']['detailed']['tips']=dict(file=str(target.relative_to(CP)),sha=digest(target))
    return dict(geometry=records,settings=settings,preflight=digest(BASE/'check.json'),
               evidence='Regions behind the ears are inferred, both acetate ends follow the posed sculpt.')


def criterion(parent,folder,before,after):
    from .stability import compare
    initial=read(BASE/'initial/distances.json')
    assembled=validate_assembly(folder,BASE/'seated')
    ok=verify_physical(initial['surfaces'],assembled['surfaces'],ear_hook.OPT['max_retained_gap_mm'])
    connected=mount.connected(assembled['joints'])
    records=compare(dict(before=parent/'matched.png',after=folder/'matched.png'),BASE/'stability')['runs']
    pair=[records[k] for k in ('before','after')]
    stable=mount.protected(*pair,ear_hook.OPT['max_projection_motion_px'])
    decision=bool(ok and connected and stable)
    return decision,dict(contacts=ok,connected=connected,stable=stable,
            surfaces=assembled['surfaces'],joints=assembled['joints'],
            identity=[entry['identity']['median'] for entry in pair],
            reprojection_px=[entry['landmarks']['mean_px']['median'] for entry in pair])


if __name__=='__main__':
    import sys
    from .surface_pass import search
    subject=WORK/read(WORK/'balance.json')['best']
    search(sys.modules[__name__],'balance','postauricular','p131_temples',
            'left90 right90 left45 right45 front back',inspect(subject),errors=(ear_hook.InvalidContact,))
