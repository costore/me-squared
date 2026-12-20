import numpy as np
import pytest
from scripts import root_band as sh


def tile():
    y,x=np.mgrid[:48,:60]
    rgb=.45+.016*np.sin(x/1.4)+.006*np.cos(y/4.)
    img=np.stack((rgb+.13,rgb,rgb-.086),-1)
    return img,dict(y=y.ravel(),x=x.ravel(),w=np.full(x.size,.84))


def test_derived_frequency_from_albedo_only():
    img,s=tile()
    f=sh.band(img,s)
    assert f.shape==s['w'].shape and .006<f.std()<.022
    assert np.isclose(sh.band(img*0+.5,s),0,atol=2.e-6).all()
    assert np.allclose(sh.band(img+.1,s),f,atol=2.e-6)


def test_contrast_preserves_support_and_saturated_faces():
    a,s=tile()
    rgb=a.reshape(-1,3)
    band=sh.band(a,s)
    w=s['w'].copy()
    w[::2]=0
    assert np.array_equal(sh.apply(rgb,band,w,0.),rgb)
    b=sh.apply(rgb,band,w,1.65)
    assert np.array_equal(b[::2],rgb[::2])
    assert np.max(abs(b-rgb))<.052
    assert np.corrcoef((b-rgb)[1::2,1],band[1::2])[0,1]>.989
    assert b[:,1].std()>rgb[:,1].std()
    assert sh.apply(rgb*0+.009,band,w,1.).min()>=0.


@pytest.mark.parametrize('gain',[-1.,np.nan,8.])
def test_no_unbounded_detail_amplification(gain):
    a,s=tile()
    with pytest.raises(ValueError):
        sh.apply(a.reshape(-1,3),sh.band(a,s),s['w'],gain)


def test_fitting_requires_the_same_exposure_count_at_both_scales():
    row=lambda v:dict(fit=dict(score=v,texture=.003,detail=.02),held=dict(score=v*4))
    match=[row(.12),row(.091),row(.089)]
    large=[row(.12),row(.072),row(.089)]
    assert sh.choose(match,large)==1
    match[2]['held']['score']=0.
    assert sh.choose(match,large)==1
    with pytest.raises(ValueError):
        sh.choose(match,large[:-1])


def test_second_resolution_must_repeat_same_treatment():
    primary=dict(trials=[0,1,2],resolution=[1280,1707],seed=9)
    large=dict(trials=[0,1,2],resolution=[3071,4096],seed=12)
    more=dict(trials=[0,2],resolution=[3071,4096],seed=16)
    repeat=dict(trials=[0,2],resolution=[1280,1707],seed=19)
    sh.verify(primary,large,repeat,more)
    for change in [dict(trials=[0,2,1]),dict(seed=19),dict(resolution=[1280,1707])]:
        with pytest.raises(ValueError):
            sh.verify(primary,dict(large,**change),repeat,more)
