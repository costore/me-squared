import numpy as np
import pytest
from scripts import vestibule as v


def test_rim_material_requires_two_distinct_verification_scales_and_seeds():
    cases=[dict(seed=j+12,resolution=[1280,1707],model='s') for j in range(4)]
    cases[-1].update(resolution=[3071,4096])
    v.confirm_capture(cases)
    for idx,change in [(1,dict(seed=12)),(3,dict(resolution=[1280,1707])),
                       (2,dict(model='f')),(2,dict(resolution=[1707,1280]))]:
        modified=[dict(p) for p in cases]
        modified[idx].update(change)
        with pytest.raises(ValueError):
            v.confirm_capture(modified)


def test_relight_validation_local_tint_vs_unstable_red():
    y,x=np.mgrid[:140,:196]
    luma=.35+.07*np.cos(y/3.)+.08*np.cos(x/6.)
    a=np.stack([luma+.19,luma,luma-.057],-1).astype('f')
    b=a.copy()
    b[52:85,68:137,0]+=.054
    assert v.stable(a,b)['passed']
    b[52:81,91:136]=[.96,.03,.06]
    assert not v.stable(a,b)['passed']
    b=a.copy()
    b[:,:,0]+=.15
    assert not v.stable(a,b)['passed']
    b[0,4]=np.nan
    with pytest.raises(ValueError):
        v.stable(a,b)


def test_full_portrait_fails_for_worse_nose_or_identity():
    a=dict(regions={k:dict(delta_e76=4.) for k in ['skin','nose','lips']},
        identity_cosine=.892,render_landmarks=dict(mean_px=2.))
    b=dict(a,regions=dict(a['regions'],nose=dict(delta_e76=3.86)))
    assert v.protect(a,b)
    assert not v.protect(b,a)
    assert not v.protect(a,dict(b,identity_cosine=.87))
    assert not v.protect(a,dict(b,render_landmarks=dict(mean_px=2.8)))
