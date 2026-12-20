"""A trim may be transferred only from the exact verified trials."""
import copy
import pytest
from scripts import curved_trim as trim


def make():
    return dict(before='first',settings=[.13,.05,.02],mesh=['r','l'],
                checks=[dict(safe=True,wire=dict(peak_mm=0.),lip=dict(peak_mm=.06)),
                        dict(safe=True,wire=dict(peak_mm=0.),lip=dict(peak_mm=.09))])


def test_only_both_original_rings_can_be_edited():
    data=make()
    assert trim.check(data,data)==pytest.approx(.09)
    b=copy.deepcopy(data)
    b['mesh'][0]='other'
    with pytest.raises(ValueError):
        trim.check(data,b)
    b['checks'][0]['wire']['peak_mm']=.01
    with pytest.raises(ValueError):
        trim.check(b,b)
    data['checks'][1]['lip']['peak_mm']=.5
    with pytest.raises(ValueError):
        trim.check(data,data)


def test_both_independent_readings_and_their_order_are_required():
    entry=dict(ok=True,metrics=[dict(score=.17),dict(score=.15)])
    tests=[dict(label=name,**entry) for name in ('native','print')]
    ok=lambda a,b:b['score']<a['score']
    assert trim.independent(tests,ok)
    assert not trim.independent(tests[::-1],ok)
    assert not trim.independent(tests[1:],ok)
    assert not trim.independent([tests[0],dict(tests[1],ok=False)],ok)
    assert not trim.independent([tests[0],dict(tests[1],metrics=entry['metrics'][::-1])],ok)


def test_section_audit_rejects_the_wrong_decision_even_if_the_metrics_are_real():
    acc=dict(initial='a',best='b',local_gate=True,skipped=[])
    outcome=dict(parent='a',local_improved=True,accepted=True,result=dict(loss=.26))
    assert trim.consistent(acc,outcome,'b',True,True,.26)
    for altered in [dict(acc,best='a'),dict(acc,initial='c'),dict(acc,local_gate=False),dict(acc,skipped=['bad'])]:
        assert not trim.consistent(altered,outcome,'b',True,True,.26)
    assert not trim.consistent(acc,outcome,'b',False,True,.26)
    assert not trim.consistent(acc,outcome,'b',True,True,.32)
    assert trim.consistent(dict(acc,best='a'),dict(outcome,local_improved=False,accepted=False),
              'b',False,True,.26)


def test_curved_section_audit_tracks_relevant_workers_config_and_test():
    step=trim.stage()
    assert step.label=='curved_trim'
    assert {'curved_trim.py','probe_curved_trim.py','probe_bevel_curve.py','frame_section.py',
            'wire_finish.py','bevel-curve.json','curve-fit.json','wire-profile.json'}<={p.name for p in step.files}
    assert all(p.is_file() for p in step.files)


def test_accepted_arc_refinement_is_retested_at_both_output_scales_before_publication():
    from scripts.pipeline import plan
    from scripts.common import ROOT,read
    labels=[s.label for s in plan()]
    a=labels.index('alloy_response')
    steps=['curved_trim','chin_variant','root_pigment','secondary_fibres','vestibule',
           'nested_turn','temple_taper','temple_grade','temple_blend','canthal_transfer']
    assert labels[a+1:a+len(steps)+4]==steps+['capture_review','cross_scale','studio']
    assert read(ROOT/'configs/capture-review.json')['input']==steps[-1]
    assert read(ROOT/'configs/cross-scale.json')['milestones'][-len(steps):]==steps
    for node in [s for s in plan() if s.label in steps]:
        assert all(path.is_file() for path in node.files)
        assert {node.label+'.py','probe_'+node.label+'.py'}<={p.name for p in node.files}
    assert {'p216_curve','p234_canthus'}<=set(read(ROOT/'configs/review.json')['reference_versions'])
