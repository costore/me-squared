import numpy as np
import pytest
from scripts import sensor


def test_paired_contrast_excludes_random_monte_carlo_noise():
    rng=np.random.default_rng(537)
    signal=rng.standard_normal((370,428))*.036+.5
    measured=[signal+.05*rng.standard_normal(signal.shape) for _ in range(2)]
    active=np.ones_like(signal,bool)
    stats=sensor.measure(signal,*measured,active)
    assert abs(stats['reproducible']-.036)<.0016
    assert abs(stats['noise']-.05)<.0016
    assert abs(stats['target']-stats['reproducible'])<.0011
    assert stats['error']<.041


def test_no_credit_for_independent_noise_or_unrelated_detail():
    rng=np.random.default_rng(501)
    target=rng.standard_normal((217,258))*.048
    uniform=target*.30
    noise=[rng.standard_normal(target.shape)*.04 for _ in range(2)]
    active=target==target
    a=sensor.measure(target,uniform,uniform,active)
    b=sensor.measure(target,*noise,active)
    assert b['reproducible']<.008 and b['noise']>.032
    assert a['error']<b['error']
    assert sensor.penalty(a)<sensor.penalty(b)


def test_texture_penalty_stops_fitting_excessive_sharpness():
    v=np.linspace(-.13,.13,200)
    active=np.full(v.shape,True)
    def score(a):
        return sensor.penalty(sensor.measure(v,v*a,v*a,active))
    assert score(1.)<score(.56) and score(1.)<score(1.45)
    assert score(.93)<score(1.12)


def test_filter_bounds_refuse_aliasing_and_duplicate_seeds():
    cfg=dict(sensor.OPT)
    sensor.validate(cfg)
    with pytest.raises(ValueError):
        sensor.validate({**cfg,'seeds':[61,61]})
    with pytest.raises(ValueError):
        sensor.validate({**cfg,'variants':[{'width':.09,'shape':'THICK'}]})
