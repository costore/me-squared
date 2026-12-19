import pytest
from pathlib import Path
import importlib.util
import numpy as np


@pytest.mark.portrait_data
def test_complete_iteration_saved():
    root=Path('checkpoints/feedback/round_00')
    assert (root/'portrait.blend').is_file()
    assert (root/'matched.png').is_file()
    assert (root/'metrics.json').is_file()
    assert (root/'comparison.png').is_file()
    assert (root/'changes.json').is_file()


def test_candidate_selection_retains_stronger_previous():
    assert importlib.util.find_spec('scripts.feedback')
    from scripts.feedback import improved
    best=dict(loss=.21,identity_cosine=.78)
    assert not improved(best,dict(loss=.22,identity_cosine=.77))
    assert not improved(best,dict(loss=.205,identity_cosine=.52))
    assert improved(best,dict(loss=.190,identity_cosine=.79))


def test_skin_color_error_is_masked_and_spatially_sensitive():
    assert importlib.util.find_spec('scripts.evaluate')
    from scripts.evaluate import region_metrics
    a=np.full((40,50,3),145,np.uint8)
    b=a.copy()
    b[25:]=0
    mask=np.zeros(a.shape[:2],bool)
    mask[:24]=True
    stats=region_metrics(a,b,mask)
    assert stats['delta_e76']<.01
    assert stats['mae_rgb']<.01
    b[10:16,18:22]=190
    assert region_metrics(a,b,mask)['delta_e76']>.2


def test_light_solver_recovers_directional_intensity():
    assert importlib.util.find_spec('scripts.feedback')
    from scripts.feedback import fit_light
    x=np.tile(np.linspace(0,1,60),(60,1))
    a=np.stack([.3*x+.02,.3*(1.-x)+.02,.3*x*x],-1)
    y=a@np.array([1.2,.7,1.])
    w=np.ones(x.shape)
    coef=fit_light(a,y,w,prior=.000001)
    np.testing.assert_allclose(coef,[1.2,.7,1.],atol=.01)


def test_projection_update_blend_limited_and_reversible():
    assert importlib.util.find_spec('scripts.feedback')
    from scripts.feedback import bounded_color
    base=np.array([[.32,.21,.1],[.32,.21,.1]])
    prop=bounded_color(base,np.array([[2.,-2.,0.],[.13,-.11,.02]]))
    assert np.max(prop/base)<1.8 and np.min(prop/base)>.48
    assert np.isclose(prop[0,2],.1)
