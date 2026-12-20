from scripts import comb_field as c,hair_angles as h
import numpy as np
import pytest


def test_hip_trial_is_not_a_cpu_control():
    assert h.backend_match('CPU',None)
    assert not h.backend_match('GPU',None)
    assert h.backend_match('CPU','HIP') and h.backend_match('GPU','HIP')
    assert not h.backend_match('GPU','CPU')
    with pytest.raises(ValueError):
        h.backend_match('GPU','other')


def test_axial_mean_ignores_tip_polarity_but_sees_gap():
    values=np.deg2rad([25,-155,205,-155])
    assert c.axis(values,np.ones(4))==pytest.approx([25.,1.])
    with pytest.raises(ValueError):
        c.axis(values,np.zeros(4))
    with pytest.raises(ValueError):
        c.axis(values,np.array([1.,0.,-1.,1.]))


def test_tangent_bounds_and_stationary_roots():
    rng=np.random.default_rng(9186)
    p=rng.uniform(.5,1.5,(14,1,3))*np.array([-74.,59.,43.])
    step=rng.normal([-1.,-.46,-.56],[.15,.14,.19],(14,3))
    q=p+np.linspace(0.,1.,5)[None,:,None]*step[:,None]
    out=c.deflect(q,step+rng.normal(0,1.6,(14,3)))
    assert np.array_equal(out[:,0],q[:,0])
    final=out[:,-1]-out[:,0]
    ratio=np.linalg.norm(final,axis=1)/np.linalg.norm(step,axis=1)
    assert ratio.min()>=.70 and ratio.max()<=1.54
    cosine=np.sum(final*step,axis=1)/np.linalg.norm(final,axis=1)/np.linalg.norm(step,axis=1)
    assert cosine.min()>=np.cos(np.deg2rad(32.))
    with pytest.raises(ValueError):
        c.deflect(q[:,:1],step)


def test_angle_from_sensor_coordinates():
    with pytest.raises(ValueError):
        c.turns(np.zeros((13,2,2)),np.ones((13,2)),np.zeros(13),np.zeros(13))
