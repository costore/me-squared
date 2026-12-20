import numpy as np
import pytest
from scripts import pantoscopic as p
from scripts.camera import Camera


def test_lower_wire_approaches_face_at_fixed_bridge_and_sensor_projection():
    cam=Camera(1280,1707,[.04,.06,.0,2.,-1.,427.,1862.])
    ring=np.array([[11.,14.,110.],[-9.,34.,110.],[13.,41.,110.]])
    shifted=p.tilt(ring,cam.origin,[0.,2.4,0.],315.,np.ones(len(ring)))
    assert shifted[0,2]<ring[0,2]-.76
    assert np.allclose(shifted[1],ring[1])
    assert shifted[2,2]>ring[2,2]
    assert np.allclose(cam.project(shifted),cam.project(ring),atol=1.e-9,rtol=0.)
    with pytest.raises(ValueError):
        p.tilt(ring,cam.origin,[0.,23.,.7],315.,np.ones(len(ring)))


def test_flat_noop_is_exact_on_fixed_anchor():
    rng=np.random.default_rng(43)
    points=rng.normal(size=(56,3))*5.+[18.,15.,110.]
    weight=np.r_[np.ones(40),np.zeros(16)]
    cam=np.array([.93,19.,428.])
    assert np.array_equal(p.tilt(points,cam,[0.,0.,0.],314.,weight),points)
    moved=p.tilt(points,cam,[.08,1.,-.3],314.,weight)
    np.testing.assert_array_equal(moved[-16:],points[-16:])


def test_model_selection_enforces_the_same_whole_region_protection():
    ref=dict(line=13.,error=16.,edge=12.,shadow=15.,streak=21.,wider=4.1)
    good=dict(ref,error=14.,shadow=13.,streak=17.)
    bad=dict(ref,error=12.,shadow=11.,streak=13.,wider=4.6)
    items=[dict(fit=v,held=h,step=[0.,j*.7,0.]) for j,(v,h) in enumerate([(ref,ref),(bad,good),(good,bad)])]
    assert p.select(items)==2
    assert p.select(items[:2])==0


def test_tilted_nominal_radii_and_actual_connections():
    source=dict(rims=np.array([[[12.,14.,109.],[10.,42.,109.]]]),radii=np.array([[.44,.44]]),
                supports=np.ones((2,52,3))*32.,temples=np.ones((2,148,3))*40.)
    cam=np.array([2.,19.,427.])
    state=p.geometry(source,cam,[0.,2.3,.04],315.)
    assert state['radii'][0,0]>.44>state['radii'][0,1]
    np.testing.assert_array_equal(state['supports'][:,-3:],source['supports'][:,-3:])
    assert p.joints({'R':[0,2,1,0],'L':[0,1,3,0]})
    for broken in ([1,2,3,0],[0,0,2,0],[0,2,0,0],[0,2,1,1]):
        assert not p.joints({'R':broken,'L':[0,1,3,0]})


def test_choose_only_when_the_independent_rerender_passes():
    ok={'verified':True,'step':[0.,1.,0.]}
    not_ok={'verified':False,'step':[0.,1.,0.]}
    assert p.finalist(ok,not_ok)==ok
    assert p.finalist(not_ok,ok)==ok
    with pytest.raises(p.frame.Indeterminate):
        p.finalist(not_ok,not_ok)
