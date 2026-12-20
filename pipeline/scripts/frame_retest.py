"""Re-screen minor inclinations against all existing controls, then render two fresh pairs."""
from .common import CP,ROOT,read,write,digest
from . import frame_consensus as search,relay
WORK=CP/'feedback'
OPT=read(ROOT/'configs/frame-retest.json')


def screen(first,second,opt=OPT):
    if len(first)!=len(second) or not first:
        raise ValueError('Different tilt exposure counts')
    ok=[]
    for i in range(1,len(first)):
        if not search.both(first,second,i):
            continue
        ratios=[relay.relative(rows[0][k],rows[i][k]) for rows in (first,second) for k in ('fit','held')]
        if max(ratios)>opt['max_single'] or max(ratios)-min(ratios)>opt['max_fluctuation']:
            continue
        score=opt['consistency']*max(ratios)+(1.-opt['consistency'])*sum(ratios)/len(ratios)
        ok.append((score,i))
    return min(ok,default=(1.,0))[1]


def verified(pairs):
    return len(pairs)==2 and all(len(rows)==2 and relay.stable(*rows) for rows in pairs)


def recover(src,lab):
    import shutil
    # An independent offline run can lack these calibration files.
    # Recompute rather than importing measurements from another model.
    if lab.exists():
        return
    roots=WORK/'rejected/p187_consensus'
    if not roots.is_dir():
        return
    for p in sorted(roots.iterdir(),reverse=True):
        old=p/'fit'/src.name
        if ((old/'decision.json').is_file() and (old/'alignment.json').is_file()
               and read(old/'alignment.json')['model']==digest(src/'portrait.blend')
               and read(old/'decision.json')['settings']==search.OPT):
            tmp=lab.with_name(lab.name+'.partial')
            shutil.copytree(old,tmp,dirs_exist_ok=True)
            tmp.replace(lab)
            return


def shortlist(src,lab,view):
    base=lab/'screen'
    recover(src,base)
    rows=search.study(src,base,view)
    winner=screen(rows['initial'],rows['repeat'])
    tests=search.bank(src,base,view)
    write(lab/'shortlist.json',dict(index=winner,profile=digest(base/'decision.json'),settings=OPT))
    return [tests[0],tests[winner]] if winner else []


def check(src,lab,view,i,opt=OPT):
    tests=shortlist(src,lab,view)
    if not tests:
        return None
    return relay.expose(src,lab/f'proof{i}',view,tests,opt['seeds'][i],opt['samples'][i])


def first(src,lab,view):
    return check(src,lab,view,0)


def second(src,lab,view):
    return check(src,lab,view,1)


def study(src,lab,view,opt=OPT):
    tests=shortlist(src,lab,view)
    if not tests:
        raise relay.frame.Indeterminate('No inclination met the full set of training and screening requirements')
    ctx=relay.context(src,lab,view)
    measurements=[]
    receipts=[]
    for i in range(2):
        pack=relay.expose(src,lab/f'proof{i}',view,tests,opt['seeds'][i],opt['samples'][i])
        measurements.append(relay.readout(ctx,pack))
        receipts.append(digest(pack/'series.json'))
    rec=dict(verified=verified(measurements),trial=tests[1],pairs=measurements,exposures=receipts,
             screen=digest(lab/'shortlist.json'),scope='Both prior spatial subsets used for screening. Repetitions test the renderer, not unseen views.')
    write(lab/'verified.json',rec)
    return rec


def proposal(parent,folder,cfg,view):
    """Use both prior spatial subsets for screening. Confirm the best repeatable correction in two new optical pairs and the full native portrait. All observations share the same photo."""
    import numpy as np
    from . import pantoscopic
    if (not view.get('ann',{}).get('nose_cast_edges') or not (parent/'optics.npz').is_file() or
        not cfg.get('optical_scene',{}).get('detailed',{}).get('window') or
        any({'standoff','relay','emitter_balance','frame_consensus'}&set(v) for v in cfg['inherited'])):
        raise relay.frame.Indeterminate('No unresolved projected frame with known reflected lamp surfaces')
    lab=folder/'fit'/parent.name
    result=study(parent,lab,view)
    if not result['verified']:
        raise relay.frame.Indeterminate('One or both new exposures failed')
    t=result['trial']
    g=relay.frame.plan(parent,view)['geometry']
    with np.load(parent/'optics.npz') as z:
        guide=pantoscopic.geometry(dict(z),np.asarray(g['eye']),t['step'],g['depth'])
    temp=folder/'retained.partial.npz'
    np.savez(temp,**guide)
    temp.replace(folder/'optics.npz')
    cfg['native']=dict(frame_retest=dict(geometry=g,guides=digest(folder/'optics.npz'),trial=t))
    return dict(inclination=t['step'],emitters=len(t['panels']),assessment=digest(lab/'verified.json'),
          note='All previous pixels enter the screen. The new seeds are independent noise realisations only.')


def main():
    from .native_pass import perform
    return perform('frame_consensus','frame_retest','p188_limit',proposal,relay.criterion,
                'front face eye bare_eye bare_face left45 right45 left90 right90',relay.frame.Indeterminate)


if __name__=='__main__':
    main()
