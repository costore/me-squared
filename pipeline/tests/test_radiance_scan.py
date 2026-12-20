import pytest
import numpy as np
from scripts import radiance_scan as r


def test_farthest_directions_cover_angular_gaps_while_retaining_the_active_fit():
    source=r.sky.bank(42,[12.])
    a=np.zeros((42,3))
    a[23]=9.
    a[31]=1.
    idx=r.choose(source,a,12,.01)
    assert idx[:2]==[23,31] and len(idx)==len(set(idx))==12
    assert idx==r.choose(source,a,12,.01)
    assert np.min(np.max(source[:,:3]@source[idx,:3].T,axis=1))>.6
    with pytest.raises(ValueError):
        r.choose(source,-a,10,.01)
    with pytest.raises(ValueError):
        r.choose(source,a,1,.01)


def test_reconstruct_sensor_in_linear_space():
    rng=np.random.default_rng(45)
    values=rng.uniform(0,1,(15,3,9))
    coeff=rng.uniform(0,.5,(9,3))
    result=r.compose(values,coeff)
    assert np.allclose(result,sum(values[:,:,i]*c for i,c in enumerate(coeff)))
    with pytest.raises(ValueError):
        r.compose(values,-coeff)
    with pytest.raises(ValueError):
        r.compose(values,coeff[:8])
    error=r.diff(result,result)
    assert error['relative']==0. and error['p95']==0.
    assert r.diff(result*.73,result)['relative']==pytest.approx(.27,abs=.002)
