from scripts import frame_retest as f
from tests.test_frame_consensus import measurement


def test_new_screen_uses_every_control_and_does_not_drop_one_eye():
    z=measurement(0.)
    winner=measurement(.068)
    a=[z,measurement(.05),winner,measurement(.2)]
    b=[z,measurement(.05),winner,measurement(.2)]
    a[3]['held']['left']*=1.08
    assert f.screen(a,b)==2
    a[1]['held']['right']*=1.07
    b[2]['held']['colour']*=1.15
    assert f.screen(a,b)==0


def test_new_camera_repeat_and_first_holdout_both_required():
    z=measurement(0.)
    p=measurement(.084)
    bad=measurement(.09)
    bad['fit']['eyes']*=1.12
    assert f.verified([[z,p],[z,p]])
    assert not f.verified([[z,p],[z,bad]])
    assert not f.verified([[z,p]])
