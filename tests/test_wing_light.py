import numpy as np
import pytest
from scripts.wing_light import fields, design, infer, rank, strength, OPT


def test_modes_are_local_and_independent_on_the_two_sides():
    coords=np.array([[-16.,-2.,115.],[16.,-2.,115.],[0.,-4.,124.],
            [-10.,3.,115.],[20.,41.,96.],[15.,-38.,111.],[18.,-2.,83.],[90.,29.,-9.]],'f')
    ray=np.tile([0.,0.,1.],(len(coords),1))
    names,steps=fields(coords,ray,OPT)
    assert steps.shape==(len(names),len(coords),3)
    assert len(names)==len(set(names))>=18
    assert np.allclose(steps[:,4:],0.,atol=.0001)
    assert steps[names.index('left.roll'),1,1]<-.63
    assert steps[names.index('left.roll'),0,1]==0.
    assert steps[names.index('right.roll'),0,1]<-.63
    assert np.linalg.norm(steps,axis=-1).max()<2.


def test_balanced_pairs_and_blind_oblique_controls():
    q=design(23,OPT)
    assert np.array_equal(q[0],np.zeros(23))
    assert q.shape[0]>47
    assert np.allclose(q[1:47:2]+q[2:47:2],0.)
    assert np.all(np.count_nonzero(q[47:],axis=1)>1)
    assert np.min(np.linalg.eigvalsh(q[1:47].T@q[1:47]))>.14
    np.testing.assert_allclose(q,design(23,OPT))


def test_inversion_is_robust_to_outliers_and_held_pixels_do_not_enter_loss():
    rng=np.random.default_rng(31)
    J=.06*rng.normal(size=(580,7))
    truth=np.array([.13,.087,-.25,.16,.11,.29,-.3])
    b=J@truth
    w=np.ones(len(b))
    w[::7]=0.
    b[::7]=5.
    x,meta=infer(J,b,w,dict(limit=.77,regular=.00000001,clip=.016))
    assert meta['cost']<.001
    np.testing.assert_allclose(x,truth,atol=.0002)
    b[4:21]=-.37
    y,_=infer(J,b,w,dict(limit=.77,regular=.00000001,clip=.016))
    np.testing.assert_allclose(y,truth,atol=.034)
    with pytest.raises(ValueError):
        infer(J,b,0*w,dict(limit=.8,regular=1.,clip=.01))


def test_independent_control_rejects_reversed_derivatives_and_rank_preserves_alignment():
    truth=np.linspace(-1.,1.,241)
    assert strength(truth,truth,np.ones(len(truth)))['correlation']>.999
    assert strength(truth,-truth,np.ones(len(truth)))['correlation']<-.99
    control=dict(loss=.084,edge=1.62,shape=1.36)
    unaligned=dict(loss=.035,edge=3.7,shape=2.76)
    match=dict(loss=.059,edge=1.47,shape=1.41)
    assert rank([control,unaligned,match],OPT)==2
