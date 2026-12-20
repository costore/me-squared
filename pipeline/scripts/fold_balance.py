"""Zero-mean, contrast-preserving upper lid response through a refracting lens."""
import cv2 as cv
import numpy as np
from .common import ROOT,CP,digest,read,write
from . import lid_coherence as prior,lid_film as film,lid_pigment as lids,response_field as rf
from . import pigment_delta as pigments
from .palpebral import map_data
from .transport import LUMA
from .feedback import load_rgb

OPT={**prior.OPT,**read(ROOT/'configs/fold-balance.json')}
WORK=CP/'feedback'


def identical(a,b,ids):
    if a.shape!=b.shape or a.ndim not in (2,3) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Mismatched surface texture')
    changed=a!=b
    if a.ndim==3:
        changed=changed.any(axis=2)
    return cv.dilate(changed.astype('u1'),np.ones((7,7),'u1')).ravel()[ids]==0


def conserve(signal,zones,limit):
    """Keep the original intrinsic exposure of each lid through the smooth support window."""
    if (not 0.<limit<=.1 or signal.ndim!=2 or zones.shape!=(*signal.shape,2)
        or np.any((zones>0.).sum(2)>1) or not np.isfinite(signal).all() or
        not np.isfinite(zones).all() or np.min(zones)<0):
        raise ValueError('Invalid lid selection')
    out=np.zeros_like(signal)
    for layer in np.moveaxis(zones,2,0):
        idx=layer>0.
        if not idx.any():
            continue
        data=signal[idx]
        weight=layer[idx].astype('d')**2
        low,high=data.min()-limit,data.max()+limit
        for _ in range(25):
            centre=.5*(low+high)
            if (np.clip(data-centre,-limit,limit)*weight).sum()>0:
                low=centre
            else:
                high=centre
        out[idx]=np.clip(data-centre,-limit,limit)
    return out


def select(data,opt=OPT):
    """Use the fitting partition to budget contrast loss. A failed test gets no further choice."""
    result=[]
    for j,base in enumerate(data[0]):
        a=base['search']
        def score(i):
            b=data[i][j]['search']
            return (b['residual']/a['residual']+b['prior_error']/a['prior_error']+
                      .8*b['spectral']+1.52*abs(opt['target_contrast']-b['contrast']))
        indices=[i for i,r in enumerate(data) if i and r[j]['search']['contrast']>=opt['contrast_reserve']
                       and rf.improvement(a,r[j]['search'],opt)]
        index=min(indices,key=score,default=0)
        result.append(index if index and rf.improvement(base['second'],data[index][j]['second'],opt) else 0)
    return result


def context(parent,folder,view):
    """Check the UV footprint, including relief and roughness, before reusing a measured response."""
    from .release_maps import channels
    if read(WORK/'lid_coherence.json')['best']=='p203_coherence':
        raise rf.Unavailable('The bounded crease response already passed')
    previous=WORK/'p198_lids'
    src=lids.source()
    if (not (previous/'calibration/derivative.json').is_file() or not (src/'optics.npz').is_file()
        or not (parent/'optics.npz').is_file() or
        any(digest(src/key)!=digest(parent/key) for key in ('optics.npz','delta.npy'))):
        raise rf.Unavailable('Unmatched sensor, lenses or mesh')
    prior.reuse(previous,folder)
    data=lids.inputs(src,folder,view)
    saved=[channels(folder,read(folder/'params.json')['material']) for folder in (src,parent)]
    unchanged=np.ones(len(data['trace']),bool)
    if set(saved[0])!=set(saved[1]):
        raise rf.Unavailable('Unmatched material channels')
    support=[]
    for key in saved[0]:
        a,b=[p[key] for p in saved]
        if a!=b and digest(a)!=digest(b):
            valid=identical(map_data(a),map_data(b),data['index'])
            support.append(dict(key=key,selected=int(valid.sum()),samples=len(valid)))
            unchanged&=valid
    ctx=film.upper(data,unchanged)
    preserved=float(ctx['weight'].sum()/max(1.,film.upper(data)['weight'].sum()))
    if preserved<.93:
        raise rf.Unavailable('Calibrated rays no longer see the same upper lid tissue')
    write(folder/'support.json',dict(examined=support,reference=src.name,source=parent.name,preserved=preserved))
    a,b,c,d=ctx['box']
    ctx['fitted']=np.log(np.maximum(.045,load_rgb(parent/'matched.png')[b:d,a:c]@LUMA))
    return ctx


def variants(src,lab,ctx,opt=OPT):
    meta=lab/'trial-set.json'
    plan=dict(scene=digest(src/'portrait.blend'),parameters=opt,record=digest(lab.parent.parent/'support.json'))
    if meta.is_file():
        doc=read(meta)
        if plan!=doc['input']:
            raise ValueError('Lid response chart mismatch')
        for item in doc['trials']:
            film.validate(src,item)
        return doc
    base=map_data(src/'albedo.png')
    trials=[dict(folder=str(src.relative_to(CP)),channels={})]
    fields=prior.directions(ctx,opt)
    for j,step in enumerate(opt['steps'][1:],1):
        dest=lab/'swatches'/str(j)
        delta=prior.tone(ctx,fields[step[2]],step,opt)
        field=conserve(delta,ctx['zone'],step[1])
        revised=rf.project(base,ctx['weight'],ctx,field,1.,step[1])
        proof=pigments.export(src,dest,'albedo',revised)
        trials.append(dict(folder=dest.relative_to(CP).as_posix(),channels=dict(albedo=proof)))
    write(meta,dict(input=plan,trials=trials))
    return read(meta)


def study(parent,lab,view,opt=OPT):
    from .generate_textures import png
    ctx=context(parent,lab.parent.parent,view)
    record=variants(parent,lab,ctx,opt)
    series=pigments.capture(parent,lab/'search',view,record['trials'],ctx['box'].tolist(),
                           opt['trial_seed'],opt['samples'],conditions=((False,False),))
    x,y,r,t=ctx['box']
    frames=[load_rgb(series/f'{i:03d}.png')[y:t,x:r] for i in range(len(record['trials']))]
    rows=[rf.evaluate(ctx,image,opt) for image in frames]
    png(lab/'study.png',np.vstack([view['rgb'][y:t,x:r].astype('f')/255.,*frames]))
    indices=select(rows,opt)
    choice=lab/'choice.json'
    write(choice,dict(rows=rows,initial=indices,series=digest(series/'series.json'),
                      trials=digest(lab/'trial-set.json')))
    for i,line in enumerate(rows):
        print('Lids',i,np.round([[r[k]['residual'],r[k]['contrast'],r[k]['drift']-rows[0][j][k]['drift']]
                for j,r in enumerate(line) for k in ('search','second')],6).tolist(),flush=True)
    outcome=dict(source=digest(choice),verified=False,attempts=[],selected=[0,0])
    print('Transfer',indices,flush=True)
    while any(indices):
        proof=film.confirm(parent,lab,view,ctx,indices,record,opt)
        outcome['attempts'].append(proof)
        if proof['accepted']==indices:
            outcome.update(verified=True,selected=indices,trial=proof['trial'])
            break
        if np.count_nonzero(proof['accepted'])>=np.count_nonzero(indices):
            raise ValueError('Cannot separate individual responses')
        indices=proof['accepted']
    write(lab/'solution.json',outcome)
    return outcome


def proposal(parent,folder,cfg,view):
    """Recover upper lid detail under neutral exposure, conserving each crease's mean pigment and allowing for resolution changes. Verify on the untouched split, in a 4K crop and a different lighting setup without glasses."""
    lab=folder/'diagnostic'/parent.name
    data=study(parent,lab,view)
    if not data['verified']:
        raise rf.Unavailable('Neither lid passed contrast, colour, energy and relighting together')
    item=data['trial']
    film.validate(parent,item)
    proof=pigments.adopt(folder,parent,'albedo',item)
    cfg['native']=dict(surface_response=dict(channels=dict(albedo=proof),choice=data['selected']))
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(source=parent.name,selected=data['selected'],albedo=proof,solution=digest(lab/'solution.json'),
                support=digest(folder/'support.json'),limits='Only the transmitted crease tone is inferred here.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    record=read(folder/'changes.json')['updates']
    lab=folder/'diagnostic'/parent.name
    result=read(lab/'solution.json')
    if (record['solution']!=digest(lab/'solution.json') or not result['verified']
         or record['selected']!=result['selected'] or record['albedo']['sha']!=digest(folder/'albedo.png')
         or record['support']!=digest(folder/'support.json') or result['source']!=digest(lab/'choice.json')
         or not result['attempts'] or result['attempts'][-1]['accepted']!=result['selected']):
        raise ValueError('Unverified lid response or colour')
    film.validate(parent,result['trial'])
    ctx=context(parent,folder,selected()[0])
    if record['support']!=digest(folder/'support.json'):
        raise ValueError('Changed surface registration at the lid')
    x,y,r,t=ctx['box']
    values=[rf.evaluate(ctx,load_rgb(p/'matched.png')[y:t,x:r],OPT) for p in (parent,folder)]
    passed={OPT['zones'][j]:all(rf.improvement(values[0][j][key],values[1][j][key],OPT)
                   for key in ('search','second')) for j in np.flatnonzero(result['selected'])}
    diff=consistency(parent,folder,before,after,['periocular','eyes','skin','brows','glasses'])
    gate=OPT['gate']
    valid=(bool(passed) and all(passed.values()) and
        diff['dino'][1]<=diff['dino'][0]*gate['dino'] and
        diff['aligned'][1]>=diff['aligned'][0]-gate['aligned'] and
        (diff['delta_e'][1,0]-diff['delta_e'][0,0])<OPT['guard_skin'] and
        (diff['delta_e'][1,1]-diff['delta_e'][0,1])<OPT['guard_eyes'] and
        np.all(diff['regional'][1,:2]<=diff['regional'][0,:2]*OPT['guard_feature']))
    return bool(valid),dict(qualified=passed,patches=values,**diff)


def main():
    from .revision import search
    return search('scalp_partition','fold_balance','p209_balance',proposal,criterion,
            'front face eye skin bare_face right45 left45',errors=(rf.Unavailable,))


if __name__=='__main__':
    main()
