import numpy as np
import pytest
from scripts import studio_quality as sq


def pose():
    return dict(position_m=[0.,-.55846,.0601],camera_matrix=[
        [1.,0.,0.,0.],[0.,.05495,-.99849,-.55846],[0.,.99849,.05495,.0601],[0.,0.,0.,1.]],
        resolution=[800,1000],lens_mm=66.,eye='Portrait • front',version='abcdefgh')


def outlines():
    a=np.linspace(0.,2.*np.pi,126)
    return np.array([np.column_stack([u+24.*np.cos(a),25.+21.*np.sin(a),np.full(len(a),108.)])
                     for u in [-33.,33.]])


def test_lens_apertures_use_vertical_gate_and_discard_rim():
    region=sq.apertures(pose(),outlines())
    assert region.shape==(2,1000,800)
    assert region[0,545,265] and region[1,545,535]
    assert not np.any(region[:,500,399])
    radii=np.sqrt(region.sum((1,2))/np.pi)
    assert np.all((radii>72.)&(radii<90.))


def test_comparison_always_uses_the_same_physical_camera_and_document():
    a=pose()
    sq.aligned(a,dict(a,samples=62))
    for option in [dict(resolution=[801,1000]),dict(lens_mm=65.),dict(eye='Portrait • face'),
                    dict(version='other')]:
        with pytest.raises(ValueError):
            sq.aligned(a,dict(a,**option))


def test_pair_detects_one_sided_reflection_but_ignores_small_displacements_and_rims():
    masks=sq.apertures(pose(),outlines())
    render=np.full((1000,800,3),.56,'f')
    render[521:567,210:333]=.08
    lens=np.roll(render,3,axis=1)*.975
    lens[:,390:430]=.98
    undisturbed=sq.proof(lens,render,masks)
    assert undisturbed['cost']<.0002
    lens[475:533,258:311]=.918
    actual=sq.proof(lens,render,masks)
    assert actual['cost']>.016
    assert actual['sides'][0]['area']>.048 and actual['sides'][1]['area']<.00001


def test_studio_score_insensitive_to_one_unstable_detection_and_rewards_an_eye_catch():
    stable={'median':.82,'q10':.811,'q90':.83}
    assert sq.identity(stable,.68)>.802
    assert sq.identity(stable,.85)-sq.identity(stable,.71)<.02
    with pytest.raises(ValueError):
        sq.identity(dict(stable,q10=.85),.73)
    strong=dict(peak=.54,cluster=.018,active=.063,near_black=.067)
    assert sq.visibility(strong)+.017<sq.visibility(dict(strong,peak=.235))
    assert sq.visibility(strong)+.01<sq.visibility(dict(strong,near_black=.35))
    assert sq.visibility(strong)+.01<sq.visibility(dict(strong,cluster=.067))


def test_production_calibration_owns_a_matched_bare_render_and_rechecks_its_quality():
    from scripts.delivery import LIGHTING
    assert LIGHTING['paired_controls'] is True
    sizes=LIGHTING['render']['sizes']
    assert sizes['bare_front']==sizes['front']
    row={'delta':.0062,'sha':'old','options':sq.OPT}
    assert not sq.verified(row,'new',.21,.2162)
    assert not sq.verified(row,'old',.216,.2162)
    assert sq.verified(row,'old',.21,.2162)
