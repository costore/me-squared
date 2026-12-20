"""Test separation of repeatable relief, Monte Carlo noise and lens transfer."""
import numpy as np
import pytest
from scripts import grain_study as g


def test_estimating_a_passband_from_two_raw_references_and_two_candidates():
    rng=np.random.default_rng(781)
    signal=rng.standard_normal((316,401))
    a,b,c,d=rng.standard_normal((4,*signal.shape))*.61
    values=g.band(signal+a,signal+b,.7*signal+c,.7*signal+d)
    assert values['stable']
    assert values['transfer']==pytest.approx(.70,abs=.02)
    assert values['relative_power']==pytest.approx(.49,abs=.015)
    assert values['noise']==pytest.approx(.61**2,abs=.015)
    assert values['fidelity']>.98


def test_independent_noise_must_not_report_detail():
    rng=np.random.default_rng(8)
    a,b,c,d=rng.standard_normal((4,162,182))
    values=g.band(a,b,c,d)
    assert not values['stable']
    assert values['transfer'] is None
    assert g.band(a,a,c,d)['fidelity'] is None


def test_checks_for_valid_registered_images():
    base=np.ones((122,123))
    with pytest.raises(ValueError):
        g.spectrum(base,base,base[:74],base)
    with pytest.raises(ValueError):
        g.spectrum(base,base,base,base*np.inf)
    assert not any(r['stable'] for r in g.spectrum(base,base,base,base))


def test_common_detail_with_isolated_offset():
    rng=np.random.default_rng(11)
    x=rng.normal(.54,.03,(216,321))
    values=g.spectrum(x,x,1.2*x+.01,1.2*x+.01)
    assert len(values)>=3
    assert all(abs(v['transfer']-1.2)<.0005 and v['fidelity']>.999 for v in values)
