import numpy as np
import pytest
from scripts import incident_layers as light


def test_unique_energy_channels_include_world_and_other_reflections():
    items=[dict(position=[.1,.2,.7]),dict(position=None),dict(position=[.2,.12,.4])]
    a=light.assignments(items)
    assert list(a)==['Key00','Key01','Key02','Fixed']
    assert a['Key01']=='WORLD' and a['Key02']=='Recovered • 02' and a['Fixed'] is None
    with pytest.raises(ValueError):
        light.assignments(items+[dict(position=None)])


def test_additive_counterfactual_is_anchored_and_preserves_unchanged_sources():
    rng=np.random.default_rng(3)
    a=rng.uniform(.05,.32,(6,7,3))
    b=rng.uniform(.05,.17,(6,7,3))
    observed=a+b+.14
    data=np.stack([a,b],-1)
    assert np.allclose(light.relight(observed,data,np.ones((2,3))),observed)
    assert np.allclose(light.relight(observed,data,np.array([[1.,0.,1.],[.8,.8,.8]])),observed-a*[0,1,0]-.2*b)
    with pytest.raises(ValueError):
        light.relight(observed,data,np.array([[-1.,0.,1.],[.8,.8,.8]]))


def test_layer_sum_rejects_mislabeled_or_missing_energy():
    rng=np.random.default_rng(4689)
    sources=rng.random((4,10,22,3))*.15
    raw=sources.sum(0)
    assert light.accounting(raw,iter(sources))['relative_mae']<1.e-6
    with pytest.raises(ValueError):
        light.accounting(raw,iter(sources[:-1]))
