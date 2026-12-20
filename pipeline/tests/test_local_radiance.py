import numpy as np
import pytest
from scripts import local_radiance as lr
from scripts import radiance_scan as rs


def test_repay_camera_light_once_and_handle_lens_rays():
    rng=np.random.default_rng(8)
    bias=rng.random((512,3))*.013
    template=rng.random((512,3,12))
    lamp=rng.random((12,3))
    measured=template+bias[:,:,None]/.9
    atten=rng.uniform(.69,1.04,(512,1))
    lit=rs.compose(template,lamp)*atten+bias
    response,report=lr.calibrate(measured,lit,bias,lamp)
    assert np.allclose(lr.predict(response,lamp,bias),lit)
    assert np.allclose(lr.predict(response,lamp*1.17,bias),(lit-bias)*1.17+bias)
    assert report['range'][0]>.67
    with pytest.raises(ValueError):
        lr.calibrate(template,lit[:1],bias,lamp)


def test_unseen_direction_and_fixed_lamp_order():
    x=np.array([[1.,0,0,1],[0.,1,0,1],[0.,0,1.,1],[-1.,0,0,1]])
    coeff=np.arange(12,dtype=float).reshape(4,3)/10
    v=lr.move(x,coeff,[.4,0.,0.])
    assert np.allclose(v.sum(0),coeff.sum(0))
    assert np.all(v[3]<coeff[3]) and v[0,0]==0
    assert np.allclose(lr.move(x,coeff,[0.,0.,0.]),coeff)
    with pytest.raises(ValueError):
        lr.move(x,-coeff,[.3,0.,0.])


def test_screening_requires_observations_beyond_fit():
    ok=dict(relative=.008,p95=.034)
    fail=dict(relative=.01,p95=.22)
    assert lr.valid([ok]*3)
    assert not lr.valid([ok,ok,fail])
    assert not lr.valid([ok])
