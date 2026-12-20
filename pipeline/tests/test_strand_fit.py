import numpy as np


def test_lateral_hairline_does_not_create_an_isolated_downward_point():
    from scripts.strand_fit import seam_line
    from scipy.interpolate import PchipInterpolator
    a=np.array([-180,-71,-55,-50,-47.4,-46.9,-32,-15,0,25,48,69,72,180])
    y=np.array([-41,21,56,86,71,97,109,110,104,109,94,23,24,-41])
    prior=PchipInterpolator(a,y)
    fitted=seam_line(prior)
    assert np.min(np.diff(fitted(np.linspace(-68,-42,80))))>=-.001
    np.testing.assert_allclose(fitted(a[6:10]),y[6:10])


def test_tensor_estimates_direction_of_real_dark_ridges():
    from scripts.strand_fit import detect_axis
    y,x=np.mgrid[:92,:97]
    gray=(.5+.32*np.sin((y-.4*x)*1.66)).astype('f')
    orient,confidence=detect_axis(gray,2.8)
    good=orient[12:-12,12:-12]
    target=np.array([1.,.4])/np.hypot(1.,.4)
    assert (abs(good@target)>.995).mean()>.94
    assert confidence[20:-20,20:-20].mean()>.7


def test_strand_group_selection_is_stable_and_strand_irregular():
    from scripts.strand_fit import pigment_gain
    assert .08<pigment_gain(np.array([32.,29.,30.,100.]),np.array([88.,75.,78.,100.]))<.38
    assert pigment_gain(np.array([90.,91.,92.]),np.array([65.,68.,79.]))>1.
