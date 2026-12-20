import numpy as np
import pytest
from scripts import stability as m


def test_invert_detector_jitter_before_comparing_to_reconstruction():
    a=np.array([[57.,24.,9.],[913.23,671.22,14.],[301.25,111.36,-22.]])
    pose=m.transform((1280,1707),[.97,.47,.012,-.013])
    r=np.c_[a[:,:2]@pose[:,:2].T+pose[:,2],a[:,2]*.97]
    assert np.allclose(m.restore(r,pose),a)
    assert not np.shares_memory(m.restore(r,pose),r)


def test_dispersion_must_show_both_systematic_and_random_component():
    points=np.random.default_rng(71).normal(size=(478,3))
    base=np.broadcast_to(points,(4,478,3))
    b=base.copy()
    b[:,1,:2]+=np.array([[1.,3.],[1.,-3.],[1.,3.],[1.,-3.]])
    shape=m.displacement(base,b)
    assert np.allclose(shape['systematic'][1],[1.,0.])
    assert np.isclose(shape['jitter'][1],3.)
    assert shape['jitter'][10]==0. and np.allclose(shape['systematic'][10],0.)
    with pytest.raises(ValueError):
        m.displacement(base,b[:1])


def test_identity_features_are_compared_without_persisting_embeddings():
    score=m.describe([.89,.88,.91,.81])
    assert score['median']==pytest.approx(.885)
    assert score['q10']<score['median']<score['q90']
    assert score['min']==.81 and score['n']==4
    with pytest.raises(ValueError):
        m.describe([1.,float('nan')])
