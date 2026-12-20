"""Keep band-limited crease contrast, with a continuous highlight guard and bounded albedo response."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from . import lid_film as film,lid_pigment as lids,response_field as rf,pigment_delta as pigments
from .palpebral import map_data
from .regions import smooth

WORK=CP/'feedback'
OPT={**film.OPT,**read(ROOT/'configs/lid-coherence.json')}


def tone(ctx,wave,step,opt=OPT):
    gain,cap,retention=step
    if not (0.<gain<=1.05 and 0.<cap<=opt['limit'] and 0.<retention<=1.15):
        raise ValueError('Excessive upper-lid response')
    lo,hi=opt['bright']
    spec=smooth((np.exp(ctx['goal'])-lo)/(hi-lo))
    pigment=cap*np.tanh(wave*gain/cap)
    return film.balance(ctx,pigment*(1.-spec*(1.-opt['highlight_ratio'])),1.,cap,opt)


def reuse(folder,dst):
    import shutil
    for root in ['rays','calibration']:
        for f in (folder/root).rglob('*'):
            rel=f.relative_to(folder)
            if (not f.is_file() or any(n.startswith('test_') for n in rel.parts)
                    or f.suffix not in ('.png','.json','.npz','.exr') or f.name.endswith('.stats.json')):
                continue
            target=dst/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.is_file():
                tmp=target.with_suffix('.clone'+f.suffix)
                shutil.copy2(f,tmp)
                tmp.replace(target)
            if digest(f)!=digest(target):
                raise ValueError('The upper-lid camera or signed controls differ')


def directions(ctx,opt=OPT):
    # Reuse the analytic transfer on three calibrated ridge priors. Reject
    # the roughness degree of freedom as it was unidentifiable in this view.
    data=dict(ctx,response=dict(result=dict(usable=False),regions=[dict(usable=False)]*2))
    return {level:film.solve(data,dict(opt,retained_band=level))[0]
            for level in sorted({u[2] for u in opt['steps'][1:]})}


def inputs(src,folder,view,opt=OPT):
    path=WORK/'p198_lids'
    if not (path/'calibration/derivative.json').exists():
        raise rf.Unavailable('No prior signed pigment response')
    if read(WORK/'lid_film.json')['best']=='p199_film':
        raise rf.Unavailable('The first upper eyelid fit already passed the light change')
    reuse(path,folder)
    return film.context(src,folder,view)


def create(src,folder,ctx,opt=OPT):
    path=folder/'trial-set.json'
    sig=dict(parent=digest(src/'portrait.blend'),options=opt,calibration=digest(
                        folder.parent.parent/'calibration/derivative.json'))
    if path.is_file():
        info=read(path)
        if info['input']!=sig:
            raise ValueError('Different crease transfer')
        for t in info['trials']:
            film.validate(src,t)
        return info
    trials=[dict(folder=str(src.relative_to(CP)),channels={})]
    waves=directions(ctx,opt)
    base=map_data(src/'albedo.png')
    for i,step in enumerate(opt['steps'][1:],1):
        change=tone(ctx,waves[step[2]],step,opt)
        tex=rf.project(base,ctx['weight'],ctx,change,1.,step[1])
        dest=folder/'variants'/f'{i:02d}'
        proof=pigments.export(src,dest,'albedo',tex)
        trials.append(dict(folder=str(dest.relative_to(CP)),channels=dict(albedo=proof)))
    write(path,dict(input=sig,trials=trials))
    return read(path)


def study(parent,lab,view,opt=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    ctx=inputs(parent,lab.parent.parent,view,opt)
    record=create(parent,lab,ctx,opt)
    series=pigments.capture(parent,lab/'search',view,record['trials'],ctx['box'].tolist(),
                            opt['trial_seed'],opt['samples'],conditions=((False,False),))
    x,y,r,t=ctx['box']
    frames=[load_rgb(series/f'{i:03d}.png')[y:t,x:r] for i in range(len(record['trials']))]
    rows=[rf.evaluate(ctx,frame,opt) for frame in frames]
    png(lab/'study.png',np.vstack([view['rgb'][y:t,x:r].astype('f')/255.,*frames]))
    indices=rf.select(rows,opt)
    for j,row in enumerate(rows):
        print('Bounded lid fit',j,[[round(q[k]['residual'],6),round(q[k]['contrast'],4)]
                    for q in row for k in ['search','second']],flush=True)
    print('Original scale',indices,flush=True)
    choice=lab/'choice.json'
    write(choice,dict(rows=rows,initial=indices,series=digest(series/'series.json'),
                      trials=digest(lab/'trial-set.json')))
    outcome=dict(source=digest(choice),verified=False,attempts=[],selected=[0,0])
    while any(indices):
        proof=film.confirm(parent,lab,view,ctx,indices,record,opt)
        outcome['attempts'].append(proof)
        if proof['accepted']==indices:
            outcome.update(verified=True,selected=indices,trial=proof['trial'])
            break
        if np.count_nonzero(proof['accepted'])>=np.count_nonzero(indices):
            raise ValueError('Unverified upper-lid field')
        indices=proof['accepted']
    write(lab/'solution.json',outcome)
    return outcome


def proposal(parent,folder,cfg,view):
    """Limit upper eyelid albedo correction in highlights. Check each side independently with an untouched lens, robust base exposure, full size and an independent illumination rig."""
    lab=folder/'diagnostic'/parent.name
    result=study(parent,lab,view)
    if not result['verified']:
        raise rf.Unavailable('No bounded upper-lid transfer passed all optical checks')
    trial=result['trial']
    film.validate(parent,trial)
    proof=pigments.adopt(folder,parent,'albedo',trial)
    cfg['native']=dict(lid_coherence=dict(channels=dict(albedo=proof)))
    return dict(selection=result['selected'],gains=[OPT['steps'][k] for k in result['selected']],
                evidence=digest(lab/'solution.json'),
                limits='One view supports projected crease colour. Fine physical depth remains inferred.')


def main():
    from .native_pass import perform
    return perform('glimmer','lid_coherence','p203_coherence',proposal,film.criterion,
             'front face eye skin bare_face right45 left45',rf.Unavailable)


if __name__=='__main__':
    main()
