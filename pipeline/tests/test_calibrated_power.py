import numpy as np
import pytest
from scripts import calibrated_power as c


def test_finite_difference_energy_gradient():
    rng=np.random.default_rng(46602)
    s=rng.random((100,3,6))*.14
    base=s.sum(axis=-1)+.01
    truth=base*rng.uniform(.9,1.04,(100,1))
    loss=c.objective(base,truth,s,np.ones_like(base),.00013,.032)
    x=np.linspace(-.12,.22,6)
    value,g=loss(x)
    assert value>0 and g.shape==(6,)
    for i,row in enumerate(np.eye(6)):
        step=1.e-6
        measured=(loss(x+step*row)[0]-loss(x-step*row)[0])/(2*step)
        assert g[i]==pytest.approx(measured,abs=1.e-8)


def test_fits_fixture_ratios_with_low_noise():
    rng=np.random.default_rng(61102)
    s=rng.random((256,3,4))*.20
    base=s.sum(2)+.13
    truth=base+np.einsum('nck,k->nc',s,np.array([.2,-.14,.09,-.23]))
    fit=c.adjust(base,truth,s,np.ones_like(base),1.e-9,.05)
    assert np.allclose(fit['power'],[1.2,.86,1.09,.77],atol=2.e-4)
    assert fit['after']<fit['before']*.01
    with pytest.raises(ValueError):
        c.adjust(base,truth,s,np.ones_like(base)*-1.,.1,.05)


def test_training_excludes_held_pixels_and_neighbours():
    mask=np.ones((50,60),bool)
    hold=np.array([[26.,11.],[10.,25.]])
    xy=c.withdraw(mask,hold,7.,44,1401)
    assert len(xy)==1401 and len(np.unique(xy,axis=0))==1401
    assert np.min(np.linalg.norm(xy[:,None]-hold,axis=2))>7.
    assert np.array_equal(xy,c.withdraw(mask,hold,7.,44,1401))
    with pytest.raises(ValueError):
        c.withdraw(mask,hold,700.,44,124)
