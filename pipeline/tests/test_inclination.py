import numpy as np
import pytest
from scripts import inclination as fit


def test_secondary_fit_stays_inside_total_budget_and_keeps_the_measured_control_first():
    for t in [[0.,2.72,0.],[.37,3.2,.0],[.19,2.58,-.46]]:
        steps=fit.window(t)
        assert steps[0]==[.0,.0,.0] and len(steps)>3
        assert np.all(np.max(abs(np.asarray(t)+steps),axis=0)<=fit.LIMIT)
        assert len(set(map(tuple,steps)))==len(steps)
        assert np.max(np.asarray(steps)[:,1])<=.91
    with pytest.raises(fit.frame.Indeterminate):
        fit.window([0.,4.2,.2])
    with pytest.raises(fit.frame.Indeterminate):
        fit.window(.16)


def test_all_adjustments_maintain_pinhole_registration_and_anchor_contact():
    cam=np.array([8.,20.,427.])
    rig=np.array([[52.,16.,109.],[17.,8.,119.],[-19.,45.,123.],[11.,21.,106.]])
    w=np.array([1.,1.,1.,0.])
    initial=[0.,2.72,0.]
    a=fit.base.tilt(rig,cam,initial,314.,w)
    for step in fit.window(initial):
        b=fit.base.tilt(a,cam,step,314.,w)
        assert np.allclose(np.cross(rig-cam,b-cam),0.,atol=1.e-9)
        assert np.array_equal(b[-1],rig[-1])


def test_guard_computes_nominal_total_and_rejects_modified_reference():
    first=[0.,2.72,0.]
    assert np.allclose(fit.combined(first,[-.08,.88,.65]),[-.08,3.60,.65])
    for stale in ([.08,1.82,.14],[np.nan,0.,.11],[.0,-.0,7.]):
        with pytest.raises(ValueError):
            fit.combined(first,stale)
