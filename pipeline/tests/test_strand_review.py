"""Local improvements do not overrule the common-camera verification."""
import pytest
from scripts import strand_review as v


def decision():
    return dict(initial='a',best='a',order=['a','b'],probes=[1,3,5],pairs=3,
        equivalent=['a'],sensor_weight=.5,settings=dict(equivalence=.00073),
        relative=dict(a=dict(eligible=True,delta=0.,sensor=0.,plate=0.,per_probe=[[0.]*3,[0.]*3]),
             b=dict(eligible=True,delta=.000736,sensor=.000743,plate=.000729,
                    per_probe=[[.01,.000743,-.003],[.000729,.02,-.001]])))


def test_replay_rank_uses_unrounded_difference():
    record=decision()
    info=v.check_choice(record)
    assert info['best']=='a' and info['local']['b']['wins']==[1,1]
    assert info['margin']==pytest.approx(.00073)
    record['relative']['b']['delta']=.00073
    with pytest.raises(ValueError):
        v.check_choice(record)
    record=decision()
    record['best']='b'
    with pytest.raises(ValueError):
        v.check_choice(record)


def test_nonzero_deltas_have_directions_and_use_independent_denominators():
    scores=[dict(held=dict(loss=5.,tone=3.),fit=dict(loss=7.,tone=6.)),
            dict(held=dict(loss=2.,tone=4.),fit=dict(loss=6.,tone=2.))]
    out=v.compare(scores,['loss','tone'])
    assert out['held']['tone']['fraction']==pytest.approx(1./3.)
    assert out['fit']['loss']['fraction']==pytest.approx(-1./7.)
    scores[0]['held']['tone']=0.
    assert v.compare(scores,['tone'])['held']['tone']['fraction'] is None
    with pytest.raises(ValueError):
        v.compare([scores[0]],['loss'])


def test_matched_area_mapping_never_fabricates_resolution():
    assert v.window([21,15,33,60],[100,120],[250,300])==[52,38,82,150]
    assert v.window([21,15,33,60],[100,120],[100,120])==[21,15,33,60]
    with pytest.raises(ValueError):
        v.window([21,-1,33,60],[100,120],[100,120])
    with pytest.raises(ValueError):
        v.window([21,15,33,60],[100,120],[201,310])


def test_includes_both_versions_of_the_calibrated_brow_response():
    roster={case[0]:case[1:3] for case in v.CFG['cases']}
    assert len(roster)==len(v.CFG['cases'])
    assert roster.get('p231_response')==['brow_inverse','brow']
    assert roster.get('p232_axes')==['brow_axes','brow']
