"""Do not convert shadows, rims or their ringing into a cut in the nose."""
import numpy as np
from scripts import regions


def test_suppress_known_cast_and_preserve_fine_isolated_signal():
    from scripts.cast_relief import confidence
    yy,xx=np.mgrid[:96,:156]
    value=np.where(xx<76,.22,.53).astype('f')+.02*np.sin(xx.astype('f')*1.7)
    cast=np.exp(-((xx-76)/8.)**6).astype('f')
    spec=np.exp(-((yy-8)/2.)**4).astype('f')
    quality=confidence(value,cast,spec,1.)
    assert quality[:11].mean()<.38
    assert quality[47,76]<.1
    assert quality[40:65,18:42].mean()>.9
    assert 0<=quality.min()<quality.max()<=1
    assert abs(np.diff(quality[42])).max()<.23


def test_contrast_limit_is_sign_preserving_and_smooth():
    from scripts.cast_relief import limited
    h=np.array([-.12,-.01,-.001,0.,.001,.01,.12],dtype='f')
    out=limited(h,np.ones_like(h),.043)
    assert np.all(np.diff(out)>0) and abs(out).max()<.043
    assert np.isclose(out[4],.001,rtol=.01)
    assert not limited(h,np.zeros_like(h),.03).any()
    np.testing.assert_allclose(out,-out[::-1],atol=.0000001)


def test_oblique_detail_near_cast_and_lips_remains_monotone():
    from scripts.cast_relief import tissue_filter
    p=np.array([[2.,2.,112.],[28.,3.,90.],[21.,29.,85.],[8.,-28.,106.]])
    mask=tissue_filter(p,np.array([0.,1.,1.,1.]),.81)
    assert mask[0]<.09 and .65<mask[1]<.95
    assert mask[3]>.7
    assert mask[2]<mask[1]
