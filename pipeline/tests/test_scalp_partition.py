"""Attribute cropped contrast before changing the geometry or the hidden pigment."""
import numpy as np
import pytest
from scripts import scalp_partition as s


def test_unknown_angular_coverage_keeps_the_frontal_follicles_and_outer_boundaries():
    d=np.linspace(-55.,9.,900)
    old=np.full_like(d,.34)+.17*np.clip((d+35.)/29.,0.,1.)
    weights=s.blend(d,np.full_like(d,63.),np.zeros_like(d))
    edit=s.pigment(weights,[.84,.83,.74],old[:,None]*np.ones((1,3)))
    assert np.allclose(edit[d<-51],.34)
    assert np.allclose(edit[d>8],.51)
    assert np.max(np.abs(edit[:,1]-old))<.059
    assert np.min(edit[(d>-35)&(d<-30),1]-old[(d>-35)&(d<-30)])>.012
    protected=s.blend(d,np.full_like(d,63.),np.ones_like(d))
    assert np.array_equal(s.pigment(protected,[.84,.83,.74],old[:,None]),old[:,None])


def test_occlusion_is_measured_as_signed_camera_response_not_baked_light():
    naked=np.array([.33,.35,.36,.39,.42,.49,.54,.56,.68])
    scalp=np.array([.29,.31,.32,.28,.33,.45,.5,.55,.62])
    out=s.split(naked,scalp)
    assert out['range']==[2,3]
    assert out['combined']==pytest.approx(.04)
    assert out['hair']==pytest.approx(.07)
    assert out['skin']==pytest.approx(-.03)
    with pytest.raises(ValueError):
        s.split(naked,scalp[:-1])


def test_measurement_uses_the_anatomical_neighbourhood_for_the_unseen_peak():
    y=np.arange(-46.5,3,3.)
    energy=np.full_like(y,.015)
    energy[y>=-8]*=2.5
    assert s.island(y,energy)>1.9
    assert s.island(y,np.ones_like(y)*.015)==pytest.approx(1.)


def test_exposures_prove_which_layer_changed():
    trials=[dict(mode=0,hide=False),dict(mode=0,hide=True)]
    rows=[dict(pose=dict(index=0),hidden=t['hide'],channels={}) for t in trials]
    s.check_trials(trials,rows)
    with pytest.raises(ValueError):
        s.check_trials(trials,rows[::-1])
    with pytest.raises(ValueError):
        s.check_trials(trials,rows[:1])
    rows[1]['channels']['albedo']={'sha':'unrelated'}
    with pytest.raises(ValueError):
        s.check_trials(trials,rows)


def test_selection_has_no_access_to_the_held_photo_score_and_no_reward_for_a_new_island():
    before=dict(fit=.13,held=.13,texture=.13,coverage=.13,orientation=.13)
    scores=[before,dict(before,fit=.131,held=.29),dict(before,fit=.130),dict(before,fit=.114)]
    optical=[dict(shadow=.027,island=1.94),dict(shadow=.009,island=1.86),
              dict(shadow=.003,island=2.41),dict(shadow=.026,island=1.82)]
    assert s.pick(scores,optical)==1
    assert s.pick(scores,[optical[0]]*4) is None


def test_relighting_alone_cannot_justify_removing_temporal_support():
    before=dict(fit=.067,held=.068,coverage=.038,texture=.014,orientation=.18)
    side=[[dict(shadow=a,island=1.9),dict(shadow=b,island=1.91)]
        for a,b in ((.021,.011),(.009,.010))]
    assert s.qualified([before,before],side)
    assert not s.qualified([before,dict(before,held=.077)],side)
    side[1][1].update(shadow=.027)
    assert not s.qualified([before,before],side)
    side[1][1].update(shadow=.009,island=2.37)
    assert not s.qualified([before,before],side)
