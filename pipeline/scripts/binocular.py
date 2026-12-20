"""Measure both eyes independently while limiting differences of vertical rotation."""
import itertools
import numpy as np
from .common import read,ROOT,write
from .feedback import WORK

OPT=read(ROOT/'configs/binocular.json')
REF=WORK/'p94_stroma'


def choose(records,controls,maximum):
    trials=[]
    for a,b in itertools.product(records[1:],repeat=2):
        indices=[a['index'],b['index']]
        selected={k:[controls[i-1][k][j] for j,i in enumerate(indices)] for k in controls[0]}
        separation=float(abs(np.diff(selected['pitch_deg'])[0]))
        if separation>maximum:
            continue
        errors=[r['train']['eyes'][i]['loss'] for i,r in enumerate((a,b))]
        trials.append(dict(indices=indices,selected=selected,
            objective=np.mean(errors)+.23*max(errors),pitch_difference=separation))
    return min(trials,key=lambda t:t['objective'])


def choice():
    record=read(REF/'ocular.json')
    options=read(REF/'goniometer/plan.json')['cfg']['alternatives']
    return choose(record['measurements'],options,OPT['max_difference_deg'])


def proposal(parent,folder,cfg,view):
    """Recombine independently measured left and right scattering and gaze, with a bound on differential pitch. Verify the combined exposure in an actual Cycles scene."""
    result=choice()
    stroma=dict(read(REF/'ocular.json')['material'],active=result['selected'])
    cfg['optical_scene'].setdefault('detailed',{})['stroma']=stroma
    cfg['quality']=OPT['samples']
    write(folder/'selection.json',result)
    return dict(options=OPT,applied=result,measured=REF.name)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .lens_attention import Exposure,errors,rgb8
    from .periocular import extract
    from .complexion import consistency
    from .stroma import inspect
    view=selected()[0]
    reader=inspect(view)
    a,b=[reader(p/'matched.png') for p in [parent,folder]]
    pose=Exposure(view)
    truth=pose(view['rgb'])
    tracking=[errors(truth,pose(rgb8(p/'matched.png',view))) for p in [parent,folder]]
    raw=[e[0] for e in extract(folder,view)]
    geometry=all(e['arc']['rmse']<1.49 and .91<e['radius']/e['reference'][2]<1.086 for e in raw)
    independent=all(y['loss']<x['loss']*OPT['single_eye_limit'] for x,y in
          zip(a['complete']['eyes'],b['complete']['eyes'],strict=True))
    quality=consistency(parent,folder,before,after,['eyes','periocular'])
    guard=OPT['guard']
    safe=(quality['dino'][1]<quality['dino'][0]*guard['patch'] and
       quality['aligned'][1]>quality['aligned'][0]-guard['identity'] and
       tracking[1]['score']<tracking[0]['score']+guard['fixation'])
    ok=independent and safe and geometry and all(b[k]['score']<a[k]['score'] for k in ('held','complete'))
    return bool(ok),dict(original=a,revised=b,fixation=tracking,individual=independent,geometry=raw,**quality)


def main():
    from .surface_pass import search
    import sys
    parent=WORK/read(WORK/'stroma.json')['best']
    reason=''
    if not (REF/'ocular.json').exists():
        reason='No per-eye surface observations'
    elif parent==REF and choice()['selected']==read(REF/'ocular.json')['setting']:
        reason='Both optima already active'
    search(sys.modules[__name__],'stroma','binocular','p95_binocular','front eye bare_eye right45',reason)


if __name__=='__main__':
    main()
