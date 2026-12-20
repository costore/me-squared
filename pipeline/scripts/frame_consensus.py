"""Select a small, reproducible optical correction with independent light transport seeds."""
from .common import CP,ROOT,read,write,digest
from . import relay
WORK=CP/'feedback'
OPT=read(ROOT/'configs/frame-consensus.json')


def consensus(first,second,opt=OPT):
    if len(first)!=len(second) or not first:
        raise ValueError('Incomplete paired exposures')
    candidates=[]
    for i,(p,q) in enumerate(zip(first,second,strict=True)):
        comparisons=[(first[0]['fit'],p['fit']),(second[0]['fit'],q['fit'])]
        if i and all(relay.approved(a,b) for a,b in comparisons):
            cost=[relay.relative(a,b) for a,b in comparisons]
            if sum(cost)/2<opt['allowed_mean'] and max(cost)-min(cost)<opt['max_disagreement']:
                score=opt['pessimism']*max(cost)+(1.-opt['pessimism'])*min(cost)
                candidates.append((score,i))
    return min(candidates,default=(1.,0))[1]


def both(first,second,i):
    return bool(i and all(relay.stable(r[0],r[i]) for r in [first,second]))


def bank(src,lab,view,opt=OPT):
    angles=dict(relay.OPT,steps=opt['steps'])
    steps=relay.basis(src,lab,view,angles)
    return [relay.treatment(steps,i,1. if i else 0.,0.) for i in range(len(steps))]


def first(src,lab,view,opt=OPT):
    tests=bank(src,lab,view,opt)
    return relay.expose(src,lab/'seed0',view,tests,opt['seeds'][0],opt['samples'][0])


def second(src,lab,view,opt=OPT):
    tests=bank(src,lab,view,opt)
    return relay.expose(src,lab/'seed1',view,tests,opt['seeds'][1],opt['samples'][1])


def study(src,lab,view,opt=OPT):
    ctx=relay.context(src,lab,view)
    a=first(src,lab,view,opt)
    b=second(src,lab,view,opt)
    first_set=relay.readout(ctx,a)
    other_set=relay.readout(ctx,b)
    trials=bank(src,lab,view,opt)
    index=consensus(first_set,other_set,opt)
    result=dict(selected=index,trial=trials[index],settings=opt,initial=first_set,repeat=other_set,
              exposures=[digest(p/'series.json') for p in [a,b]],verified=False)
    if both(first_set,other_set,index):
        proof=relay.expose(src,lab/'seed2',view,[trials[0],trials[index]],opt['seeds'][2],opt['samples'][2])
        values=relay.readout(ctx,proof)
        result.update(confirmation=values,verified=relay.stable(*values),replay=digest(proof/'series.json'))
    write(lab/'decision.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Estimate a small whole-frame correction using the worse of two independent Cycles exposures. Keep both eyes protected and require a third seed to validate the cast shadow."""
    import numpy as np
    from . import pantoscopic
    if (not view.get('ann',{}).get('nose_cast_edges') or not (parent/'optics.npz').is_file() or
        not cfg.get('optical_scene',{}).get('detailed',{}).get('window') or
        any({'standoff','relay','emitter_balance'}&set(v) for v in cfg['inherited'])):
        raise relay.frame.Indeterminate('The frame already passed, or the lighting rig has no paired measurements')
    lab=folder/'fit'/parent.name
    record=study(parent,lab,view)
    if not record['verified']:
        if 'confirmation' not in record:
            raise relay.frame.Indeterminate('Selected angle failed initial screening, so a third exposure was not acquired')
        raise relay.frame.Indeterminate('The third exposure did not confirm the selected angle')
    trial=record['trial']
    geo=relay.frame.plan(parent,view)['geometry']
    with np.load(parent/'optics.npz') as raw:
        change=pantoscopic.geometry(dict(raw),np.asarray(geo['eye']),trial['step'],geo['depth'])
    temp=folder/'optics.partial.npz'
    np.savez(temp,**change)
    temp.replace(folder/'optics.npz')
    cfg['native']=dict(frame_consensus=dict(geometry=geo,guides=digest(folder/'optics.npz'),trial=trial))
    return dict(inclination=trial['step'],light_count=len(trial['panels']),record=digest(lab/'decision.json'),
          warning='Three lighting trials on the same photograph, with no additional viewing angle.')


def main():
    from .native_pass import perform
    return perform('emitter_balance','frame_consensus','p187_consensus',proposal,relay.criterion,
                   'front face eye bare_eye bare_face left45 right45 left90 right90',relay.frame.Indeterminate)


if __name__=='__main__':
    main()
