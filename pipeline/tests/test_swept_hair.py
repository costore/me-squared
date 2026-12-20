import numpy as np
import pytest
from scripts.camera import Camera
from scripts import swept_hair as s


def test_ray_comb_preserves_each_control_point_and_roots():
    cam=Camera(1440,1800,[.012,.047,-.075,0.,0.,420.,1888.])
    t=np.linspace(0.,1.,6)
    p=np.tile((np.array([-76.,57.,35.])+t[:,None]*[-.91,-.51,-.84])[None],(5,1,1))
    gain=np.array([-.36,-.23,0.,.21,.44])
    q=s.follow(cam.origin,p,gain,.96)
    np.testing.assert_allclose(cam.project(q),cam.project(p),atol=1.e-8)
    assert np.array_equal(p[:,0],q[:,0])
    assert np.allclose(p[2],q[2])
    length=lambda v:np.linalg.norm(v[:,-1,1:]-v[:,0,1:],axis=1)
    assert np.all(np.diff(length(q))>0.)
    assert np.max(np.linalg.norm(q-p,axis=2))<=.96001


def test_no_direction_flip_or_overshoot_on_shallow_angle():
    p=np.tile(np.linspace([0.,68.,32.],[1.5,67.,32.05],6)[None],(2,1,1))
    cam=np.array([0.,0.,465.])
    q=s.follow(cam,p,np.array([-1.,1.]),.53)
    assert np.all(np.isfinite(q))
    assert np.all(np.linalg.norm(q-p,axis=2)<.531)
    assert np.all(q[:,0,1]>q[:,-1,1])
    with pytest.raises(ValueError):
        s.follow(cam,p,np.array([np.nan,.1]),.53)
