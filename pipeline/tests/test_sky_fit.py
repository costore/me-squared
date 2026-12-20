import numpy as np
import pytest
from scripts import sky_fit as s


def test_radiance_integral_and_resolution_invariance():
    bank=s.bank(48,[18.,34.])
    env=s.lobes(s.a.wt.directions(140,240),bank[:8])
    assert np.max(abs(env.mean(0)-.25))<.003
    rgb=s.render(bank[:8],np.ones((8,3)),(378,754))
    assert rgb.shape==(378,754,3)
    assert np.min(rgb)>=0 and np.isfinite(rgb).all()
    omega=s.a.wt.radiance(rgb,42,58)
    assert np.allclose(omega.mean((0,1)),2.,atol=.01)
    with pytest.raises(ValueError):
        s.render(bank[:8],np.ones((7,3)),(32,64))
    with pytest.raises(ValueError):
        s.render(bank[:8],-np.ones((8,3)),(32,64))


def test_registered_positive_fit_from_training_region():
    rng=np.random.default_rng(12)
    design=rng.uniform(.01,.31,(480,3,19))
    spec=rng.uniform(.0,.1,(90,19))
    x=np.zeros(19)
    x[[2,4,6]]=np.array([.67,1.27,.34])
    target=(design@x)*np.array([1.03,1.,.947])[None]
    fit=np.arange(len(target))%3!=0
    p=s.solve(design,spec,target,fit,s.OPT['profiles']['soft'])
    assert p['mae']<.028
    assert np.min(p['energy'])>=0
    assert np.count_nonzero(np.sum(p['energy'],axis=1)>.12)>=3
    changed=target.copy()
    changed[~fit]=.12
    q=s.solve(design,spec,changed,fit,s.OPT['profiles']['soft'])
    assert np.allclose(p['energy'],q['energy'])
    for bad in [-design,design[:90]]:
        with pytest.raises(ValueError):
            s.solve(bad,spec,target,fit,s.OPT['profiles']['soft'])


def test_region_fields_need_calibrated_orientation():
    eye=np.array([[.0,1.,.0],[.0,.0,1.],[-1.,0.,0.]])
    spread=s.bank(14,[27.])
    with pytest.raises(ValueError):
        s.lobes(eye*.8,spread)
    with pytest.raises(ValueError):
        s.bank(18,[0.])
