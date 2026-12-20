"""A better reflection should follow the same camera and retain the eye itself."""
import numpy as np
import pytest
from scripts import studio_finish as s


def test_global_and_local_gates_are_independent():
    q=dict(jump=.45,slope=.4,mean=1.2,glint_ratio=1.01,iris=1.1,core=1.5)
    assert s.passes(q)
    assert not s.passes(dict(q,mean=2.1))
    assert not s.passes(dict(q,glint_ratio=.72))
    assert not s.passes(dict(q,slope=.99))
    assert not s.passes(dict(q,jump=1.))
    assert not s.passes(dict(q,iris=5.))
    assert not s.passes(dict(q,core=np.inf))


def test_best_single_crop_cannot_override_an_unsafe_second_camera():
    clean=dict(jump=.34,slope=.4,mean=.75,glint_ratio=1.01,iris=.65,core=.8)
    broken=dict(clean,jump=.26,slope=.2,glint_ratio=1.33)
    modest=dict(clean,jump=.55,slope=.69)
    assert s.winner({'a':dict(front=clean,face=broken),'b':dict(front=modest,face=modest)})=='b'
    assert s.winner({'a':dict(front=clean,face=broken)}) is None
    with pytest.raises(ValueError):
        s.winner({'a':dict(front=clean)})


def test_wet_highlight_is_sensitive_to_loss_of_luminance_and_blocked_glare():
    rng=np.random.default_rng(0)
    h,w=190,295
    y,x=np.mgrid[:h,:w]
    ref=rng.uniform(12,16,(h,w))
    candidate=ref.copy()
    mask=(x-103)**2+(y-84)**2<30**2
    ref[(x-105)**2+(y-75)**2<7**2]+=118.
    candidate[(x-105)**2+(y-75)**2<7**2]+=39.
    assert s.specularity(candidate,mask)<s.specularity(ref,mask)*.4
    with pytest.raises(ValueError):
        s.specularity(ref,~np.ones_like(mask))


def test_unpaired_survivors_cannot_inflate_lighting_gain():
    a={k:np.array([1.,0.]) for k in range(17)}
    b={**a,15:np.array([0.,1.]),16:np.array([0.,1.])}
    c={k:v for k,v in a.items() if k<15}
    q=s.triplets(a,b,c,12)
    assert q['count']==15
    assert q['mean']==pytest.approx(0.)
    assert q['base']==q['new']==1.
    with pytest.raises(ValueError):
        s.triplets(a,b,c,16)
    with pytest.raises(ValueError):
        s.triplets(a,b,{1:np.array([np.nan,1.])},1)


def test_publish_requires_iris_region_large_canvas_and_screened_change():
    local=dict(jump=.49,slope=.56,mean=.92,glint_ratio=1.07,iris=.61,core=2.)
    record=dict(crop=local,full=dict(mae=.6,q99=3.8),identity=dict(mean=-.002),overlap=True)
    assert s.checked(record)
    assert not s.checked(dict(record,overlap=False))
    assert not s.checked(dict(record,full=dict(mae=.6,q99=14.)))
    assert not s.checked(dict(record,identity=dict(mean=-.023)))
    assert not s.checked(dict(record,crop=dict(local,jump=.92)))
