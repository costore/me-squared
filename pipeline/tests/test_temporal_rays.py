"""A new temple comb can change depth while locking every projected shaft point."""
import numpy as np
import pytest
from scripts import temporal_rays as t
from scripts.camera import Camera


def test_tip_after_comb_still_has_the_same_angular_radius_and_projection():
    rng=np.random.default_rng(2)
    cam=Camera(1280,1707,[.03,-.02,.012,5.,-2.,430.,1804.])
    root=rng.normal([-69,62,42],1.,size=(260,3))
    increment=rng.normal([-1.,-.51,-.43],.05,size=(260,3))
    p=root[:,None,:]+increment[:,None,:]*np.linspace(0,1,5)[None,:,None]
    r=np.broadcast_to(np.linspace(.04,.021,5),p.shape[:2]).copy()
    tip=rng.uniform(-.59,.39,len(root))
    q,s=t.distribute(cam,p,r,tip)
    assert np.array_equal(p[:,0],q[:,0])
    assert np.max(abs(cam.project(p)-cam.project(q)))<1.e-10
    assert np.max(abs(r/cam.depth(p)-s/cam.depth(q)))<1.e-11
    assert np.max(abs((q[:,-1,2]-p[:,-1,2])-tip))<1.e-10
    assert np.array_equal(p,t.distribute(cam,p,r,np.zeros(len(root)))[0])
    with pytest.raises(ValueError):
        t.distribute(cam,p,r,tip*18)


def test_falloff_detects_dark_reversal_and_requires_support():
    k=np.linspace(-48.,6.,900)
    y=np.linspace(63.,170.,len(k))
    dark=y-48.*np.exp(-.5*((k+7.)/3.2)**2)
    w=np.ones(len(k))
    smooth=t.measure(k,w,y)
    result=t.measure(k,w,dark)
    assert result['penalty']>smooth['penalty']+6.
    assert result['max_drop']>12.
    with pytest.raises(ValueError):
        t.measure(k,np.zeros_like(k),dark)
