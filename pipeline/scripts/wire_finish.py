"""Estimate the anisotropic response of the metal eyewire and its recessed trim."""
import numpy as np
from .common import CP,ROOT,digest,read,write
OPT=read(ROOT/'configs/wire-finish.json')
WORK=CP/'feedback'


def brush(vertices):
    if (vertices.ndim!=3 or vertices.shape[0]<32 or vertices.shape[2]!=3
            or not np.isfinite(vertices).all()):
        raise ValueError('Unregistered metal extrusion')
    avg=np.mean(vertices,axis=1)
    forward=np.roll(avg,-1,axis=0)-np.roll(avg,1,axis=0)
    length=np.linalg.norm(forward,axis=1)
    if length.min()<1.e-7:
        raise ValueError('Degenerate eyewire section')
    return np.repeat((forward/length[:,None])[:,None,:],vertices.shape[1],axis=1)


def material(initial,step):
    if len(initial)!=2 or len(step)!=9 or not np.isfinite(step).all():
        raise ValueError('Expected two materials with nine response coefficients')
    a,b,c,d,e,f,g,h,i=step
    result=[]
    for j,v in enumerate(initial):
        row=dict(v,rgb=[k*(a,b)[j] for k in v['rgb']],alpha=v['alpha']*(c,d)[j],
                    aniso=(e,f)[j],angle=g)
        if not j:
            row.update(coat=v['coat']*h,weight=v['weight']*i)
        if (not .035<=row['alpha']<=.59 or not .02<=row['coat']<=.38 or not 0<=row['weight']<.78
            or not 0.<=row['angle']<=1. or not 0.<=row['aniso']<.93
            or not 0.<min(row['rgb'])<=max(row['rgb'])<=.66):
            raise ValueError('Invalid coating parameters')
        result.append(row)
    return result


def passes(a,b,opt=OPT):
    return all(b[k]<=a[k]*v for k,v in opt['guard'].items())


def choose(records,opt=OPT):
    base=records[0]
    ok=[i for i,row in enumerate(records) if i and passes(base['fit'],row['fit'],opt)]
    idx=min(ok,key=lambda i:records[i]['fit']['score'],default=None)
    if idx is not None and passes(base['held'],records[idx]['held'],opt):
        return idx
    return None


class Weak(ValueError):
    pass


def expose(src,lab,view,steps,seed,samples,height=None,cpu=False):
    from .runtime import blender
    from .production_batches import on
    from .optical_series import check
    from .exposure_cache import retain_cpu
    from .pigment_delta import resized
    from .waterline import border
    from .wire_profile import layout
    setup=layout(src,view)[0]
    size=setup['wh']
    box=setup['box']
    spec=dict(model=digest(src/'portrait.blend'),trials=[dict(params=v) for v in steps],box=box,
              resolution=size,border=border(box,size),samples=samples,seed=seed)
    if height:
        target=[round(height*size[0]/size[1]),height]
        area=resized(box,size,target)
        spec.update(native=size,native_box=box,resolution=target,box=area,border=border(area,target))
    plan=lab/'plan.json'
    if not plan.exists():
        write(plan,spec)
    if read(plan)!=spec:
        raise ValueError('Inconsistent trial for brushed eyewire')
    summary=lab/'series.json'
    if not summary.is_file():
        blender('Brushed frames','probe_wire_finish','study',lab,file=src/'portrait.blend',log=lab/'cycles.log')
    rows=read(summary)
    if check(lab,rows):
        shape=rows[0]['geometry']
        for row,step in zip(rows,steps,strict=True):
            capture=row['geometry']
            if capture!=dict(shape,settings=step,finish=material(shape['initial'],step)):
                raise ValueError('The spectacle geometry or absolute shader settings changed')
        return lab
    if cpu:
        raise ValueError('Unpaired metal controls')
    retain_cpu(lab)
    with on('CPU'):
        return expose(src,lab/'cpu',view,steps,seed,samples,height,True)


def pilot(src,lab,view,opt=OPT):
    from .wire_profile import reader
    folder=expose(src,lab,view,opt['steps'],opt['seed'],opt['samples'])
    judge=reader(src,view)[-1]
    records=[judge(folder/f'{i:03d}.png') for i in range(len(opt['steps']))]
    choice=choose(records,opt)
    doc=dict(measured=records,choice=choice,table=digest(folder/'series.json'),
          path=str(folder.relative_to(CP)))
    write(lab/'baseline.json',doc)
    print('Finish',choice, np.around([[row[t]['score'] for t in ('fit','held')]
                  for row in records],6),flush=True)
    return doc


def confirmed(initial,final,opt=OPT):
    if len(initial['eyes'])!=2 or len(final['eyes'])!=2:
        return False
    return all(passes(initial[group],final[group],opt)
          and all(new[group][key]<=old[group][key]*scale
                      for old,new in zip(initial['eyes'],final['eyes'],strict=True)
                      for key,scale in opt['per_eye'].items()) for group in ('fit','held'))


def study(parent,lab,view,opt=OPT):
    from .wire_profile import reader
    src=WORK/read(WORK/'fold_balance.json')['best']
    if digest(parent/'optics.npz')!=digest(src/'optics.npz'):
        raise Weak('Different lens mount from fitted source')
    base=lab/'finish'/src.name
    training=pilot(src,base,view,opt)
    idx=training['choice']
    if idx is None:
        raise Weak('Fit or held rim arcs failed to improve')
    series=read(CP/training['path']/'series.json')
    doc=dict(trial=dict(params=opt['steps'][idx]),expected=series[idx]['geometry'],
             index=idx,training=digest(base/'baseline.json'),tests=[])
    options=[opt['steps'][i] for i in (0,idx)]
    judge=reader(parent,view)[-1]
    for run,seed,samples,size in [('native',opt['test_seed'],opt['test_samples'],None),
                                  ('print',opt['proof_seed'],opt['proof_samples'],opt['height'])]:
        path=expose(parent,lab/'proof'/parent.name/run,view,options,seed,samples,size)
        if read(path/'series.json')[1]['geometry']!=doc['expected']:
            raise ValueError('Independent proof changed the frames')
        rows=[judge(path/f'{i:03d}.png') for i in range(2)]
        ok=confirmed(*rows,opt)
        doc['tests'].append(dict(run=run,pair=rows,passed=ok,folder=str(path.relative_to(CP)),
                                      series=digest(path/'series.json')))
        print('Metal proof',run,ok,[row['held']['score'] for row in rows],flush=True)
        write(lab/'proof'/parent.name/'solution.json',doc)
        if not ok:
            raise Weak('Brushed metal did not improve both withheld arcs at '+run)
    return doc


def proposal(parent,folder,cfg,view):
    """Compare physically brushed local metal on both rings. Fix section, placement, lens, illumination and face. Test on held arcs, another seed, and an oversampled photograph."""
    if not cfg.get('glasses',{}).get('precision') or not cfg.get('optical_scene',{}).get('bevel'):
        raise Weak('No individually registered optical bevel')
    proof=study(parent,folder,view)
    cfg['native']=dict(wire_finish={key:proof[key] for key in ('trial','expected')})
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(choice=proof['index'],solution=digest(folder/'proof'/parent.name/'solution.json'),
               provenance='Observed rim contrast only. Metal finish estimated from the reference, not measured.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .wire_profile import reader
    file=folder/'proof'/parent.name/'solution.json'
    proof=read(file)
    if (digest(file)!=read(folder/'changes.json')['updates']['solution'] or
        [t['run'] for t in proof['tests']]!=['native','print'] or
        not all(confirmed(*t['pair']) and digest(CP/t['folder']/'series.json')==t['series']
                for t in proof['tests']) or
        read(folder/'prepared.json')['statistics']!=proof['expected']):
        raise ValueError('Missing proof of the wire response')
    judge=reader(parent,selected()[0])[-1]
    pair=[judge(p/'matched.png') for p in (parent,folder)]
    regions=['glasses','eyes','head']
    stats=consistency(parent,folder,before,after,regions)
    mae=np.array([[d['regions'][k]['mae_rgb'] for k in regions] for d in (before,after)])
    g=OPT['final']
    ok=(confirmed(*pair) and stats['dino'][1]<=stats['dino'][0]*g['dino']
          and stats['aligned'][1]>=stats['aligned'][0]-g['identity']
          and np.all(mae[1]<=mae[0]*g['mae'])
          and np.all(stats['delta_e'][1]<=stats['delta_e'][0]*g['delta'])
          and after['loss']<=before['loss']*g['loss'])
    return bool(ok),dict(arcs=pair,mae=mae,**stats)


def main():
    from .native_pass import perform
    return perform('fold_band','wire_finish','p213_brush',proposal,criterion,
                   'front face right45 left45 eye right90 left90',Weak)


if __name__=='__main__':
    main()
