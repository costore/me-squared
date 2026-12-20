"""A damped correction to measured residuals using a verified optical derivative."""
import numpy as np
from .common import read,write,ROOT,CP,digest
from . import response_field as rf
from .regions import blur,smooth
from .transport import LUMA
WORK=CP/'feedback'
SET=read(ROOT/'configs/residual-polish.json')
OPT={**rf.OPT,**SET,'proof':dict(rf.OPT['proof'],samples=SET['proof_samples'],seed=SET['proof_seed'])}


def reliability(before,after,active,px,opt=OPT):
    if before.shape!=active.shape or after.shape!=active.shape or px<=0.:
        raise ValueError('Incompatible image support')
    scale=opt['profile_sigma_px']*px
    def rms(d):
        residual=d-blur(d,2.65*px)
        return np.sqrt(np.maximum(0.,blur(residual**2*active,scale)/np.maximum(.06,blur(active,scale))))
    initial=rms(before)
    remaining=rms(after)
    reduction=1.-remaining/np.maximum(1.e-7,initial)
    strength=smooth((reduction-opt['min_reduction'])/(opt['trusted_reduction']-opt['min_reduction']))
    return strength*smooth((initial-opt['min_signal'])/opt['min_signal'])


def source():
    decision=read(WORK/'response_field.json')
    if decision['best']==decision['initial']:
        raise rf.Unavailable('The first calibrated skin update was not adopted')
    return WORK/decision['best']


def partition(ctx,valid,selected):
    """Keep valid control pixels for scoring, but restrict pigment changes to verified zones."""
    zones=ctx['zone']
    if (len(selected)!=zones.shape[2] or valid.shape!=zones.shape[:2] or
            any(type(i) is not int or not 0<=i<len(rf.OPT['steps']) for i in selected)):
        raise ValueError('Unexpected calibration region choices')
    enabled=np.asarray(selected)>0
    if not np.any(enabled):
        raise rf.Unavailable('No accepted region to polish')
    ctx['enabled']=enabled
    ctx['zone']*=valid[:,:,None]
    ctx['area']*=valid
    if not np.all(enabled):
        # The calibrated regions have disjoint support. A rejected zone
        # remains in the reference statistics and is excluded at both scales.
        ctx['area']=np.minimum(ctx['area'],ctx['zone'][:,:,enabled].max(axis=2))
        if ctx['area'].sum()<100:
            raise rf.Unavailable('Insufficient eligible skin tissue')


def restrict(ctx,ids):
    return [i if ok else 0 for i,ok in zip(ids,ctx['enabled'],strict=True)]


def inputs(parent,lab,view,opt=OPT):
    from .feedback import load_rgb
    from .codec_prior import BASE
    owner=source()
    if not all(digest(owner/f)==digest(parent/f) for f in
          ['delta.npy','albedo.png','roughness.png','specular.png','pores.png','subsurface.png']):
        raise rf.Unavailable('The calibrated skin changed between revisions')
    stored=owner/'calibration'
    rec=read(stored/'derivative.json')
    meta=read(stored/'coordinates.json')
    guide=read(BASE/'prior.json')
    if (guide['photo']!=view['row']['sha256'] or guide['sha']!=digest(BASE/'guidance.npz')
        or meta['spec']['photo']!=guide['photo'] or meta['spec']['settings']!=rf.OPT
        or meta['sha']!=digest(stored/'coordinates.npz') or rec['sha']!=digest(stored/'derivative.npz')
        or rec['spec']['domain']!=meta['sha'] or rec['spec']['observation']!=digest(stored/'paired/series.json')):
        raise ValueError('Lost differential measurement provenance')
    prev=WORK/read(owner/'changes.json')['parent']
    history=read(owner/'diagnostic'/prev.name/'solution.json')
    if not history['verified'] or history['trial']['channels']['albedo']['sha']!=digest(owner/'albedo.png'):
        raise ValueError('Different first transfer')
    with np.load(stored/'coordinates.npz') as z:
        ctx=dict(z)
    with np.load(stored/'derivative.npz') as z:
        ctx['delta']=z['transfer']
    ctx['excitation']=rf.excitation(ctx,rf.OPT)*ctx['guard']
    x,y,r,t=ctx['box']
    crop=np.s_[y:t,x:r]
    truth=np.log(np.maximum(.04,view['rgb'][crop].astype('f')@LUMA/255.))
    with np.load(BASE/'guidance.npz') as z:
        a,b,valid=[z[k][crop] for k in ('luma','guide','valid')]
    goal=truth+opt['restore_fraction']*np.log(np.maximum(.04,b)/np.maximum(.04,a))
    partition(ctx,valid,history['selected'])
    def render(path):
        return np.log(np.maximum(.04,load_rgb(path/'matched.png')[crop]@LUMA))
    current=render(owner)
    old=render(prev)
    px=view['row']['face_width_px']/710.
    signal=reliability(goal-old,goal-current,ctx['area'],px,opt)
    from .raster import sample
    ctx['trace']*=sample(signal.astype('f'),ctx['sites'])
    amount=np.average(signal,weights=ctx['area'])
    if amount<opt['min_verified_support']:
        raise rf.Unavailable('Too few sites were improved by the previous correction')
    ctx.update(goal=goal,truth=truth,px=px,fitted=current,signal=signal)
    spec=dict(record=rec,measured=owner.name,weight=float(amount),control=digest(owner/'matched.png'),
             initial=digest(prev/'matched.png'),inputs=digest(owner/'calibration/derivative.json'))
    if not np.all(ctx['enabled']):
        spec['enabled']=ctx['enabled'].tolist()
    file=lab/'calibration/derivative.json'
    if not file.exists():
        write(file,spec)
    if read(file)!=spec:
        raise ValueError('A different pair of transfer images is registered')
    return ctx


def shoot(src,folder,view,opt=OPT):
    from .pigment_delta import capture
    ctx=inputs(src,folder.parent.parent,view,opt)
    trials=rf.trials(src,folder,ctx,opt)
    return capture(src,folder/'search',view,trials,ctx['box'].tolist(),opt['trial_seed'],opt['samples'],
                       ((False,False),))


def study(src,folder,view,opt=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    path=shoot(src,folder,view,opt)
    ctx=inputs(src,folder.parent.parent,view,opt)
    x,y,r,t=ctx['box']
    frames=[load_rgb(path/f'{k:03d}.png')[y:t,x:r] for k in range(len(opt['steps']))]
    values=[rf.evaluate(ctx,frame,opt) for frame in frames]
    for j,raw in enumerate(values):
        print('Residual',j,np.round([[a[split]['residual'] for a in raw] for split in ['search','second']],6),flush=True)
    ids=restrict(ctx,rf.select(values,opt))
    choice=folder/'choice.json'
    write(choice,dict(rows=values,first=ids,sha=digest(path/'series.json'),trials=digest(folder/'trial-set.json')))
    png(folder/'support.png',ctx['signal']*ctx['area'])
    png(folder/'study.png',np.vstack([view['rgb'][y:t,x:r].astype('f')/255.,*frames]))
    result=dict(selected=ids,attempts=[],verified=False,source=digest(choice))
    while any(ids):
        row=rf.confirm(src,folder,view,ctx,ids,opt)
        result['attempts'].append(row)
        if ids==row['accepted']:
            result.update(selected=ids,trial=row['trial'],verified=True)
            break
        if np.count_nonzero(ids)<=np.count_nonzero(row['accepted']):
            raise ValueError('The residual check cannot add any region')
        ids=row['accepted']
    write(folder/'solution.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Re-evaluate the previous pigment update, use its measured spatial improvement as a confidence mask, and shrink the allowed step. Require new paired Cycles exposures on two scales."""
    from .pigment_delta import adopt
    origin=source()
    if digest(parent/'albedo.png')!=digest(origin/'albedo.png') or digest(parent/'delta.npy')!=digest(origin/'delta.npy'):
        raise rf.Unavailable('No compatible base pigment')
    # A preceding temple-only change retains the same measured skin response.
    result=study(origin,folder/'diagnostic'/origin.name,view)
    if not result['verified']:
        raise rf.Unavailable('No region justified a further correction at two scales')
    proof=adopt(folder,parent,'albedo',result['trial'])
    cfg['native']=dict(residual_polish=dict(channels=dict(albedo=proof)))
    return dict(adopted=result['selected'],gains=[OPT['steps'][x] for x in result['selected']],
          evidence=digest(folder/'diagnostic'/origin.name/'solution.json'),limits=OPT['limit'],
          calibration=read(folder/'calibration/derivative.json'),note='Existing skin atlas only. This fit is constrained by the same photograph.')


def criterion(parent,folder,before,after):
    from .feedback import load_rgb
    from .complexion import consistency
    from .analyze_photos import selected
    spec=read(folder/'prepared.json')['statistics']['channels']['albedo']
    path=folder/'diagnostic'/source().name
    result=read(path/'solution.json')
    if (not result['verified'] or result['source']!=digest(path/'choice.json') or
         spec['sha']!=digest(folder/'albedo.png') or spec['source']!=digest(parent/'albedo.png')):
        raise ValueError('Different residual calibration')
    ctx=inputs(parent,folder,selected()[0])
    x,y,r,t=ctx['box']
    rows=[rf.evaluate(ctx,load_rgb(p/'matched.png')[y:t,x:r],OPT) for p in [parent,folder]]
    selected_ids=np.flatnonzero(result['selected'])
    verified={OPT['zones'][j]:all(rf.improvement(rows[0][j][k],rows[1][j][k],OPT)
                        for k in ['search','second']) for j in selected_ids}
    d=consistency(parent,folder,before,after,OPT['zones']+['skin','head'])
    g=OPT['gate']
    ok=(bool(verified) and all(verified.values()) and d['dino'][1]<=d['dino'][0]*g['dino'] and
        d['aligned'][1]>=d['aligned'][0]-g['aligned'] and
        np.max(d['delta_e'][1]-d['delta_e'][0])<g['colour'] and
        np.all(d['regional'][1,:3]<=d['regional'][0,:3]*g['regional']))
    return bool(ok),dict(qualified=verified,patches=rows,seams=spec['seams'],**d)


def main():
    from .native_pass import perform
    return perform('swept_hair','residual_polish','p197_residual',proposal,criterion,
        'front face eye bare_face skin left45 right45 left90 right90',rf.Unavailable)


if __name__=='__main__':
    main()
