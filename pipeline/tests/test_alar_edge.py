import numpy as np
import pytest
from scripts import alar_edge as ae


def test_only_shared_lateral_displacement_under_multiple_optical_conditions_is_eligible():
    cases=np.repeat(np.linspace(-.3,2.1,69)[None],3,axis=0)
    weight=np.ones_like(cases)
    w=ae.stable(cases,weight)
    assert w.min()>.99
    cases[1,13:29]+=4.
    assert np.all(ae.stable(cases,weight)[13:29]==0.)
    weight[2,42]=0
    assert ae.stable(cases,weight)[42]==0.
    with pytest.raises(ValueError):
        ae.stable(cases[:1],weight[:1])


def test_independent_curve_does_not_fit_unseen_rows_and_does_not_extend_past_edges():
    y=np.arange(72.)
    z=2.7-.036*y
    held=ae.split(len(y))
    coeff=ae.fit(y,z,np.ones(len(y)),held)
    assert np.mean(abs(ae.predict(coeff,y)-z))<.14
    z[held]+=4.7
    np.testing.assert_allclose(ae.predict(ae.fit(y,z,np.ones(len(y)),held),y),
                               ae.predict(coeff,y),atol=1.e-7)
    assert np.all(ae.predict(coeff,np.float32([-49.,152.]))==0.)


def test_capture_window_contains_rim_and_nostril_controls_with_margin():
    view={'row':{'face_width_px':710},
          'ann':{'alar':[[119,155],[107,171],[238,191]],
                 'nostrils':[[[141,211],[163,226]],[[211,201],[226,234]]]},
          'rgb':np.zeros((315,305,3))}
    x,y,r,b=ae.bounds(view)
    assert x<92 and y<127 and r>252 and b>256


def test_operation_is_sided_bounded_and_preserves_all_camera_depths():
    from scripts.camera import Camera
    camera=Camera(1280,1707,[.013,.01,-.009,0.,0.,407.,1850.])
    anchor=np.array([[18.,1.,109.],[20.,.0,80.],[3.,1.,110.],[-18.,1.,109.],[19.,36.,103.]])
    x,y=camera.project(anchor)[0]
    axis=np.arange(-31.,32.)
    fit=ae.fit(axis,np.repeat(2.,len(axis)),np.ones_like(axis),ae.split(len(axis)))
    row=dict(side=1,top=y,scale=1.,coeff=fit,line=np.full_like(axis,x),rows=axis,aperture=None)
    out=ae.deform(anchor,camera,[row])
    np.testing.assert_allclose(camera.depth(anchor),camera.depth(out),atol=1.e-6)
    np.testing.assert_allclose(out[1:],anchor[1:],atol=1.e-9)
    assert .17<out[0,0]-anchor[0,0]<.48
    row['side']=-1
    np.testing.assert_allclose(ae.deform(anchor,camera,[row])[0],anchor[0])


def test_unreliable_nostril_shadow_does_not_change_aperture_width():
    ref=(np.array([106.,75.]),np.array([5.9,3.7]))
    observed=(np.array([106.4,75.3]),np.array([7.,3.4]))
    good=ae.aperture(ref,[observed]*3,1.)
    assert -.12<good['stretch'][0]<-.025
    assert np.linalg.norm(good['move'])<.5
    distant=(observed[0]+3.,observed[1]*1.34)
    bad=ae.aperture(ref,[observed,observed,distant],1.)
    assert bad is None


def test_interpolated_motion_tapers_before_shadowed_samples():
    w=np.zeros(81)
    w[38:69]=1.
    x=np.arange(len(w))
    t=ae.trust(w,x)
    assert t[:24].max()==0.
    assert t[53]>.96
    assert np.max(abs(np.diff(t)))<.12
