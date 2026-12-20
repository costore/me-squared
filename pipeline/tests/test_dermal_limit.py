import numpy as np
import pytest
from scripts import dermal_limit as l


def test_regional_protection_keeps_original_zeroes_and_is_continuous():
    x=np.linspace(0.,1.,500)
    k=l.soft_knee(x,.362,6)
    assert k[0]==1 and 0<k[-1]<.366
    assert np.all(np.diff(x*k)>=0)
    assert np.max(x*k)<.362
    assert np.max(np.abs(np.diff(k,n=2)))<.0001
    assert np.allclose((x*k)[:34],x[:34],atol=.001)
    for invalid in (np.array([-1.,0.]),np.array([np.nan]),np.array([1.32])):
        with pytest.raises(ValueError):
            l.soft_knee(invalid,.36,5)


def test_local_coverage_is_tied_to_the_existing_uv_not_the_camera():
    ids=np.array([[0,1,2,3],[1,4,5,2]])
    uv=np.array([[[.125,.875],[.375,.875],[.375,.625],[.125,.625]],
                 [[.625,.875],[.875,.875],[.875,.625],[.625,.625]]])
    image=np.arange(16).reshape(4,4)/15.
    w=l.local(ids,uv,image,6)
    assert np.allclose(w*15,[0.,1.5,5.5,4.,3.,7.])
    with pytest.raises(ValueError):
        l.local(ids,uv-3,image,6)
    with pytest.raises(ValueError):
        l.local(ids,uv,image,7)
