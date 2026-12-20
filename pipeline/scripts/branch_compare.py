"""Before releasing a measured edit, replay production selection in an isolated output tree."""
from .common import ROOT,CP,read,write,digest
from . import capture_review as cr,cross_scale as xs
from .study_fork import locked


def slots(first,stages,locations,maximum):
    prior=first['detail']
    final=[first['best'],first['initial']]
    for stage in reversed(stages):
        f=next((loc/(stage+'.json') for loc in locations if (loc/(stage+'.json')).is_file()),None)
        if f is None:
            raise FileNotFoundError(stage)
        key=read(f)['best']
        if key in prior and prior[key]['eligible']:
            final.append(key)
    keep=list(dict.fromkeys(final))[:maximum]
    return [k for k in prior if k in keep]


def save(path,data,build):
    if build and not path.exists():
        write(path,data)
    if read(path)!=data:
        raise ValueError('Changed branch measurements at '+str(path))


def compare(extra,build=False):
    """Trials have one sensor, one response and one actual packed scene per 4K finalist."""
    from .feedback import verify_round
    if not extra or any(not item.isidentifier() for item in extra) or not CP.is_relative_to(ROOT/'checkpoints/rehearsal'):
        raise ValueError('Requires an isolated, named study and immutable primary records')
    ledger=ROOT/'checkpoints/feedback'
    parent=read(ledger/(cr.OPT['input']+'.json'))['best']
    for k in extra:
        node=read(xs.WORK/(k+'.json'))
        if node['initial']!=parent:
            raise ValueError('Experiment no longer starts from the last verified portrait')
        parent=node['best']
    names=cr.ancestry(xs.WORK,parent,cr.OPT['window'])
    base=CP/'rehearsal/selection'/extra[-1]
    frames={k:xs.WORK/k/'matched.png' for k in names}
    for key in names:
        verify_round(xs.WORK/key)
    capture=cr.review(frames,base/'native',build,dict(cr.OPT,input=extra[-1]))
    save(base/'native.json',capture,build)
    stages=xs.OPT['milestones']+list(extra)
    keys=slots(capture,stages,[xs.WORK,ledger],xs.OPT['maximum'])
    print('Elected at native size',capture['best'],'finalists',keys,flush=True)
    images={}
    files={}
    source={}
    for key in keys:
        images[key],files[key]=xs.sensor(key,CP/'rehearsal/response',False)
        source[key]=digest(xs.WORK/key/'portrait.blend')
    camera=locked([read(v.with_suffix('.json')) for v in images.values()])
    estimates,evidence=cr.measurements(images,base/'plates',build,files)
    n=read(base/'native/transforms/stability.json')
    p=read(base/'plates/transforms/stability.json')
    if any(n['spec'][k]!=p['spec'][k] for k in ('settings','photo','weights')):
        raise ValueError('Mismatched perturbations')
    native={k:capture['detail'][k]['metrics'] for k in keys}
    choice=xs.consensus(capture['best'],xs.packet(keys,native,n),xs.packet(keys,estimates,p))
    report=dict(**choice,order=keys,scene_sha=source,locked=camera,extra=list(extra),
          sensor=native,full_resolution=estimates,evidence=evidence,prior=digest(base/'native.json'),
          settings=dict(xs.OPT,milestones=stages))
    save(base/'choice.json',report,build)
    for k in keys:
        rel=choice['relative'][k]
        print('Change',k,rel['delta'],rel['blocked'],flush=True)
    print('Chosen',choice['best'],choice['pairs'],choice['equivalent'])
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stages',nargs='+')
    p.add_argument('--build',action='store_true')
    args=p.parse_args()
    compare(args.stages,args.build)
