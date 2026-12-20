import numpy as np
import pytest
from scripts import comb_test as ct


def test_selected_gradient_orientation_across_physical_bands():
    y,x=np.mgrid[0:128,0:256]
    xy=np.c_[x[10:-10,10:-10].ravel(),y[10:-10,10:-10].ravel()].astype('f')
    d=xy[:,0]*.20-40.
    w=np.ones_like(d)
    for degrees in [0.,27.,-53.]:
        angle=np.deg2rad(degrees)
        img=np.sin((np.cos(angle)*x-np.sin(angle)*y)*.25).astype('f')*42.+112.
        q=ct.stripes(img,xy,d,w,3126)
        assert np.allclose(q['angle'],degrees,atol=.4)
        assert q['gap']<.4
    with pytest.raises(ValueError):
        ct.stripes(y*0.,xy,d,w,3800)


def test_recheck_must_retain_camera_and_optical_contrast():
    angular=lambda gap:dict(gap=gap,span=35.0)
    fields=lambda val:{key:angular(val) for key in ct.h.ANGLES}
    cost=dict(right45=.6,right90=.7)
    assert ct.guard(True,cost,fields(22),fields(38),fields(17))['accepted']
    assert not ct.guard(False,cost,fields(20),fields(38),fields(17))['accepted']
    assert not ct.guard(True,cost,fields(30),fields(38),fields(17))['accepted']
    assert not ct.guard(True,cost,fields(17),fields(38),fields(42))['accepted']
    assert not ct.guard(True,dict(cost,right90=.98),fields(20),fields(38),fields(17))['accepted']
