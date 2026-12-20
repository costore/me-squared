"""A rejected region stays measurable in both proof exposures and immutable in every candidate."""
import pytest
import numpy as np
from scripts import residual_polish as m


def regions():
    h,w=98,313
    yy,xx=np.indices((h,w))
    layer=np.eye(3,dtype='f')[xx//105]
    return dict(zone=layer,area=layer.max(2),truth=np.sin(xx*.26).astype('f')*.01,
                goal=np.cos(yy*.46).astype('f')*.01,px=1.)


def test_inactive_zone_is_measurable_but_cannot_change():
    ctx=regions()
    valid=np.ones_like(ctx['area'])
    valid[:10]=0
    m.partition(ctx,valid,[0,2,3])
    assert ctx['area'].sum()>0 and ctx['area'][:,:105].max()==0
    assert ctx['zone'][:,:,0].sum()>8000 and ctx['zone'][:10].max()==0
    sample=np.full((*valid.shape,3),.32,'f')
    measured=m.rf.evaluate(ctx,sample)
    assert len(measured)==3 and np.isfinite(measured[0]['second']['prior_error'])
    assert m.restrict(ctx,[4,1,0])==[0,1,0]


def test_whole_zone_retains_exact_existing_weights():
    ctx=regions()
    valid=np.random.default_rng(9).uniform(.8,1.,ctx['area'].shape).astype('f')
    z=ctx['zone']*valid[:,:,None]
    a=ctx['area']*valid
    m.partition(ctx,valid,[2,2,3])
    np.testing.assert_array_equal(ctx['area'],a)
    np.testing.assert_array_equal(ctx['zone'],z)
    assert m.restrict(ctx,[1,0,3])==[1,0,3]


def test_bad_calibration_provenance_raises():
    valid=np.ones_like(regions()['area'])
    for values in [[-1,0,2],[False,4,9],[1,2],[0,1.4,3]]:
        with pytest.raises(ValueError):
            m.partition(regions(),valid,values)
    with pytest.raises(m.rf.Unavailable):
        m.partition(regions(),valid,[0,0,0])
