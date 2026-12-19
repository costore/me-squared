"""Isolate physical contacts from the sensitivity of an image landmark detector."""
from copy import deepcopy
import os
import numpy as np
from . import ear_hook,mount,postauricular
from .common import CP,ROOT,read,write,digest
from .feedback import WORK

OPT=read(ROOT/'configs/mount-pair.json')
BASE=CP/'38_support_controls'


def decision(before,after,motion,identity,minimum):
    if (len(before)<3 or len(before)!=len(after)
            or len({item['seed'] for item in before})!=len(before)):
        raise ValueError('Expected repeated, independent, paired random seeds')
    error=[]
    features=[]
    counts=[]
    for a,b in zip(before,after):
        if any(a.get(key)!=b.get(key) for key in
                ('seed','samples','device','camera','lens_mm','resolution')):
            raise ValueError('Unmatched test and control')
        left,right=({s['index']:s for s in record['observed']} for record in (a,b))
        keys=sorted(set(left)&set(right))
        if len(keys)<minimum:
            raise ValueError('Insufficient identical detector perturbations')
        counts.append(len(keys))
        for label,out in [('landmarks',error),('sface',features)]:
            out.append([right[i][label]-left[i][label] for i in keys])
    e,f=map(np.concatenate,(error,features))
    per_seed=np.array([np.median(t) for t in error])
    per_identity=np.array([np.median(t) for t in features])
    log=dict(paired_transforms=len(e),common=counts,median_change_px=np.median(e),
             median_change_sface=np.median(f),per_seed_px=per_seed,per_seed_sface=per_identity,
             mean_change_px=e.mean(),mean_change_sface=f.mean(),
             bounds=dict(reprojection_px=motion,identity_drop=identity))
    if not np.isfinite(e).all() or not np.isfinite(f).all():
        raise ValueError('Nonfinite sensitivity statistics')
    return bool(np.median(e)<motion and np.median(f)>=-identity and
                np.median(per_seed)<motion and np.median(per_identity)>=-identity and
                e.mean()<motion and f.mean()>=-identity),log


def change_only_support(before,after):
    after=deepcopy(after)
    changed=after['optical_scene']['detailed'].pop('tips',None)
    return bool(changed and before==after)


def acquire(parent,folder,opt):
    from .runtime import blender
    folder.mkdir(exist_ok=True,parents=True)
    job=dict(scene=digest(parent/'portrait.blend'),samples=opt['samples'],seeds=opt['seeds'],
             code=digest(ROOT/'scripts/probe_repeats.py'))
    path=folder/'request.json'
    if path.exists() and read(path)!=job:
        raise ValueError('Stale camera test')
    write(path,job)
    def receipt(seed):
        image=folder/(str(seed)+'.png')
        meta=image.with_suffix('.json')
        if not image.is_file() or not meta.is_file():
            return None
        result=read(meta)
        if (result['inputs']==digest(path) and result['sha']==digest(image)
                and seed==result['seed'] and opt['samples']==result['samples']):
            return result
    if not all(receipt(k) for k in opt['seeds']):
        blender(parent.name+' repeats','probe_repeats',folder,file=parent/'portrait.blend',log=folder/'seeds.log')
    info=[receipt(k) for k in opt['seeds']]
    if not all(info):
        raise ValueError('Incomplete fixed-seed exposure')
    return info


def controlled(a,b,folder,opt=OPT):
    from .stability import compare
    models=(a,b)
    exposure=[acquire(t,folder/t.name,opt) for t in models]
    if len(set(m['device'] for h in exposure for m in h))!=1:
        # Failed HIP jobs cannot be paired with CPU controls. Recalculate both on CPU.
        keep=os.environ.get('PORTRAIT_DEVICE')
        try:
            os.environ['PORTRAIT_DEVICE']='CPU'
            folder=folder/'cpu'
            exposure=[acquire(t,folder/t.name,opt) for t in models]
        finally:
            if keep is None:
                os.environ.pop('PORTRAIT_DEVICE',None)
            else:
                os.environ['PORTRAIT_DEVICE']=keep
    seeds=opt['seeds']
    names={(t.name+'_'+str(k)):folder/t.name/(str(k)+'.png') for t in models for k in seeds}
    runs=compare(names,folder/'sensitivity')['runs']
    for t,tests in zip(models,exposure):
        for sample in tests:
            sample['observed']=runs[t.name+'_'+str(sample['seed'])]['observed']
    ok,record=decision(*exposure,opt['max_reprojection_px'],opt['max_identity_drop'],opt['minimum_pairs'])
    write(folder/'paired.json',dict(ok=ok,proof=record,scenes=[t.name for t in models]))
    return ok,record


def inspect(parent):
    cfg=read(parent/'params.json')
    BASE.mkdir(exist_ok=True,parents=True)
    reason='No precision mount'
    if (parent/'optics.npz').exists() and cfg.get('glasses',{}).get('precision'):
        before=postauricular.validate_assembly(parent,BASE/'initial')
        reason=('' if any(before['surfaces']['Earpiece.'+s]['crossings'] for s in 'RL') else
                'Already rests clear of both ears')
    write(BASE/'check.json',dict(initial=parent.name,reason=reason))
    return reason


def proposal(parent,folder,cfg,view):
    """Re-solve contact with 70 μm relief, holding camera, shading, sampling and all facial geometry fixed. Recheck three additional paired renders at equal sample counts."""
    from .surface_contact import Surface
    skin=Surface.surface(CP/cfg['material']['bake_dir'])
    options=dict(ear_hook.OPT,sectors=mount.OPT['sectors'],smoothing=mount.OPT['smoothing'],gap_mm=OPT['gap_mm'])
    parts,records={},{}
    with np.load(parent/'optics.npz') as data:
        for i,side in enumerate('RL'):
            original=data['temples'][i,86:]
            path,stats=ear_hook.seat(skin,original,options)
            if (stats['after_mm']<=0. or stats['max_move_mm']>options['displacement_mm']
                    or stats['max_step_change_mm']>options['step_mm'] or stats['volume_mm3']<=0.
                    or not np.array_equal(path[:4],original[:4])):
                raise ear_hook.InvalidContact('Unsafe deformed earpiece')
            parts[side]=ear_hook.wrap(path,options['sectors'],cap=True)
            records[side]=stats
    target=folder/'tips.npz'
    np.savez_compressed(target,**parts)
    cfg['optical_scene']['detailed']['tips']=dict(file=str(target.relative_to(CP)),sha=digest(target))
    if not change_only_support(read(parent/'params.json'),cfg):
        raise ValueError('Expected unchanged physical inputs except the ear supports')
    return dict(geometry=records,options=options,comparison=OPT,
                evidence='Postauricular contact is an inference, no rear view was supplied.')


def criterion(parent,folder,before,after):
    check=postauricular.validate_assembly(folder,BASE/'fit')
    initial=read(BASE/'initial/distances.json')
    clear=mount.valid(initial['surfaces'],check['surfaces'],ear_hook.OPT['max_retained_gap_mm'])
    connected=mount.connected(check['joints'])
    stable,stats=controlled(parent,folder,BASE/'repeat')
    return bool(clear and connected and stable),dict(contacts=clear,connected=connected,stable=stable,
                proof=stats,surfaces=check['surfaces'],joints=check['joints'])


if __name__=='__main__':
    import sys
    from .surface_pass import search
    subject=WORK/read(WORK/'incidence.json')['best']
    search(sys.modules[__name__],'incidence','mount_pair','p133_support',
           'left90 right90 front left45 right45',inspect(subject),errors=(ear_hook.InvalidContact,))
