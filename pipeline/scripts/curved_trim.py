"""Independent release test for a curved, physically mounted trim section."""
import math
from .common import CP,read,write,digest


def check(observed,expected):
    if observed!=expected or len(expected['checks'])!=2 or len(expected['mesh'])!=2:
        raise ValueError('Both registered section meshes must match the approved probe')
    peak=0.
    for item in observed['checks']:
        value=item['lip']['peak_mm']
        if (not item['safe'] or item['wire']['peak_mm']!=0. or
                not math.isfinite(value) or not 0<=value<=.35):
            raise ValueError('Motion of a fixed wire or excessive movement in the mounted trim')
        peak=max(value,peak)
    return peak


def independent(tests,passing):
    return ([t['label'] for t in tests]==['native','print'] and
            all(t['ok'] and len(t['metrics'])==2 and passing(*t['metrics']) for t in tests))


def proposal(parent,folder,cfg,view):
    """Fit the curved inlay to 320 cross sections without moving the face, lenses, painted wire, lights or camera. Qualify the fit by repeated exposures at the original and 4096-pixel image scales."""
    from . import bevel_curve,curve_fit,wire_finish
    if not cfg.get('glasses',{}).get('precision') or not cfg.get('optical_scene',{}).get('bevel'):
        raise wire_finish.Weak('No fitted metal inlay')
    root=folder/'bench'
    bevel_curve.pilot(parent,root/'curve-1',view)
    comparison=curve_fit.survey(parent,root,view)
    verified=curve_fit.proof(parent,root,view,comparison)
    if not verified or not verified['passed'] or not independent(verified['tests'],wire_finish.confirmed):
        raise wire_finish.Weak('No trim passed both independent exposures')
    index=comparison['fit_winner']
    expected=verified['expected']
    maximum=check(expected,expected)
    if expected['settings']!=comparison['trials'][index]['field'].tolist():
        raise ValueError('The measured trim differs from the optimisation output')
    cfg['native']=dict(curved_trim=dict(trial=dict(params=expected['settings']),expected=expected))
    cfg['quality']=read(parent/'params.json')['quality']
    # Match the evidence format of the independent metal finish inspection.
    tests=[dict(run=row['label'],pair=row['metrics'],passed=row['ok'],
                folder=str((root/'independent'/row['label']).relative_to(CP)),series=row['series'])
                for row in verified['tests']]
    solution=folder/'proof'/parent.name/'solution.json'
    write(solution,dict(index=index,tests=tests,expected=expected,training=verified['fit']))
    return dict(choice=index,solution=digest(solution),peak_mm=maximum,
                alternative_sets=len(comparison['trials']),observations=digest(root/'independent/results.json'),
                provenance='Inferred polish profile from one photograph. The camera and face are unchanged.')


def criterion(parent,folder,before,after):
    from . import wire_finish
    from .pixel_audit import file
    calibration=folder/'bench/independent/results.json'
    if digest(calibration)!=read(folder/'changes.json')['updates']['observations']:
        raise ValueError('Stale optical measurement')
    record=read(calibration)
    if (not record['passed'] or not independent(record['tests'],wire_finish.confirmed)
            or record['fit']!=digest(folder/'bench/section-tests/measurements.json')):
        raise ValueError('Inconsistent trim validation')
    check(read(folder/'prepared.json')['statistics'],record['expected'])
    for name in ['delta.npy','bindings.npz','optics.npz','albedo.png','pores.png','roughness.png']:
        if digest(folder/name)!=digest(parent/name):
            raise ValueError('Unexpected facial or optical change '+name)
    if not file(folder/'matched.png')['ok']:
        raise ValueError('Invalid colour in new exposure')
    return wire_finish.criterion(parent,folder,before,after)


def consistent(report,changes,trial,local,admissible,loss):
    expected=bool(local and admissible)
    return (not report['skipped'] and report['local_gate'] and
            report['initial']==changes['parent'] and changes['result']['loss']==loss and
            changes['local_improved']==local and changes['accepted']==expected and
            report['best']==(trial if expected else report['initial']))


def audit(parent,folder,report):
    """Check the calibration against its images, then repeat the release decision."""
    from . import curve_fit,wire_finish,wire_profile,optical_series,native_pass,polish,feedback
    from .analyze_photos import selected
    import json
    from .common import _plain,ROOT
    native_pass.confirm(parent,folder,'curved_trim')
    if read(folder/'scene.json')['source']!=digest(folder/'prepared.json'):
        raise ValueError('Unexpected source of the confirmed trim')
    changes=read(folder/'changes.json')
    before=feedback.verify_round(parent)
    after=feedback.verify_round(folder)
    base=folder/'bench'
    survey=read(base/'section-tests/measurements.json')
    solution=read(base/'independent/results.json')
    photo=selected()[0]
    judge=wire_profile.reader(parent,photo)[-1]
    # All files must already exist. Verification cannot trigger new inference.
    runs=read(folder/'post/scores.json')['runs']
    if any(runs[s.name]['image_sha256']!=digest(s/'matched.png') for s in (parent,folder)):
        raise ValueError('Portrait score does not cover the measured trim')
    job=digest(parent/'portrait.blend')
    for step in ('curve-1','section-tests','independent/native','independent/print'):
        site=base/step
        plan=read(site/'plan.json')
        data=read(site/'series.json')
        if (not optical_series.check(site,data) or plan['model']!=job or
                plan['worker']!=digest(ROOT/'scripts/probe_bevel_curve.py')):
            raise ValueError('Foreign trim exposures')
        for row in data:
            check(row['geometry'],row['geometry'])
    # Re-select without using any of the held arcs or independent exposures.
    trials=curve_fit.proposals(parent,base/'curve-1',photo)
    frame=base/'section-tests'
    rows=[judge(frame/f'{i:03d}.png') for i in range(len(trials))]
    viable=[i for i,row in enumerate(rows[1:],1) if wire_finish.passes(rows[0]['fit'],row['fit'])]
    best=min(viable,key=lambda i:rows[i]['fit']['score'],default=None)
    if (best is None or best!=survey['fit_winner'] or not survey['eligible'] or
          not wire_finish.confirmed(rows[0],rows[best]) or survey['options']!=curve_fit.OPT or
          survey['request']!=digest(frame/'plan.json') or survey['sensor']!=digest(frame/'series.json') or
          survey['base']!=digest(base/'curve-1/series.json') or
          survey['comparisons']!=json.loads(json.dumps(rows,default=_plain)) or
          survey['trials']!=json.loads(json.dumps(trials,default=_plain)) or
          solution['expected']!=read(frame/'series.json')[best]['geometry']):
        raise ValueError('Unable to reproduce optical section choice')
    for test in solution['tests']:
        site=base/'independent'/test['label']
        data=read(site/'series.json')
        pair=[judge(site/f'{i:03d}.png') for i in range(2)]
        if (test['series']!=digest(site/'series.json') or data[1]['geometry']!=solution['expected'] or
            test['metrics']!=json.loads(json.dumps(pair,default=_plain))):
            raise ValueError('Unregistered confirmation image')
    local,details=criterion(parent,folder,before,after)
    passed=polish.accept(before,after,local)
    if (changes['diagnostic']!=json.loads(json.dumps(details,default=_plain)) or
             not consistent(report,changes,folder.name,local,passed,after['loss'])):
        raise ValueError('Inconsistent result on the whole head')
    return dict(verified=True,choice=best,observations=len(trials),
                paired_held=[row['held']['score'] for row in details['arcs']])


def stage():
    from dataclasses import replace
    from .pipeline import family
    step=family('curved_trim','curved_trim','curved_trim.json',216,216,[],
        'curved_trim probe_curved_trim bevel_curve probe_bevel_curve curve_fit frame_section '
        'wire_finish wire_profile probe_relay bevel native_pass revision optical_series production_batches '
        'waterline regions transport complexion raster pigment_delta exposure_cache feedback polish pixel_audit',
        configs=['bevel-curve','curve-fit','wire-finish','wire-profile','pixel-audit','polish'])
    def verify():
        files,summary=step.validate()
        work=CP/'feedback'
        report=read(work/'curved_trim.json')
        parent=work/read(work/'alloy_response.json')['best']
        if (report['initial']!=parent.name or (report['skipped'] and
                (summary['renders'] or summary['selected']!=parent.name))):
            raise ValueError('Unexpected branch in trim selection')
        if not report['skipped']:
            summary['optics']=audit(parent,work/'p216_curve',report)
        return files,summary
    return replace(step,validate=verify)


def main():
    from .native_pass import perform
    from .wire_finish import Weak
    return perform('alloy_response','curved_trim','p216_curve',proposal,criterion,
                   'front eye face left45 right45 left90 right90',Weak)


if __name__=='__main__':
    main()
