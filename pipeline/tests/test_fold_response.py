"""The secondary under-eye study is disjoint from the upper lid and photometrically bounded."""
import numpy as np
import pytest
from scripts import fold_response as m


def test_only_the_lower_periocular_region_can_be_active():
    y,x=np.indices((125,176))
    areas=np.stack([(x<65)&(y<53),(x>101)&(y<53),y>71],axis=2).astype('f')
    base=dict(area=areas.max(2),zone=areas,guard=areas.max(2),px=1.,
              trace=np.ones(4,'f'),sites=np.array([[50,21],[112,92],[81,76],[110,34]],'f'))
    p=m.lower(base,np.array([True,False,True,True]))
    assert p['zone'].shape==(125,176,1)
    assert p['area'][:65].max()==0.
    assert np.allclose(p['weight'],[0.,0.,1.,0.])
    assert np.all(base['trace']==1.)
    with pytest.raises(ValueError):
        m.lower(dict(base,zone=areas[:,:,:2]),np.ones(4,bool))


def test_a_bounded_ridge_step_rejects_brightness_bias():
    y,x=np.mgrid[:92,:180]
    ctx=dict(area=np.ones(x.shape,'f'),px=1.)
    ridge=np.cos(.77*x).astype('f')*.051
    residual=np.sin(1.46*y).astype('f')*.035
    base=m.field(ctx,residual,ridge,[1.21,.35])
    changed=m.field(ctx,residual,ridge,[1.21,.0])
    assert np.max(abs(base))<=.065 and np.mean(base*ridge)>np.mean(changed*ridge)
    assert abs(np.mean(base))<.0006
    with pytest.raises(ValueError):
        m.field(ctx,residual,ridge,[1.21,1.4])


def test_fold_check_requires_a_strict_spectral_match_against_the_same_source():
    assert m.OPT['proof']['seed']!=m.lids.OPT['proof']['seed']
    assert m.OPT['trial_seed']!=m.lids.OPT['trial_seed']
    assert m.OPT['gate']==m.lids.OPT['gate']
    assert m.OPT['minimum_gain']>=m.lids.OPT['minimum_gain']


def test_merging_cannot_overwrite_the_earlier_eye_pass():
    base=np.full((11,17,3),.53,'f')
    modified=base.copy()
    modified[2,5]*=1.1
    delta=base.copy()
    delta[9,8]*=.92
    target=m.merge(base,modified,delta)
    assert np.array_equal(target[9,8],delta[9,8])
    assert np.array_equal(target[2,5],modified[2,5])
    delta[3,6]*=.95
    with pytest.raises(m.rf.Unavailable):
        m.merge(base,modified,delta)
