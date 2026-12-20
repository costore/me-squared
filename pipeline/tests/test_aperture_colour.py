import numpy as np
import pytest
from scripts import aperture_colour as c


def test_equal_radiance_correction_keeps_angular_sources_positive():
    rgb=np.array([[.44,1.,.37],[.27,.23,1.],[1.,.62,.2]])
    proposal=np.array([[.48,.09],[.19,.14],[-.70,.52]])
    x=c.transfer(rgb,proposal)
    assert x[0,0]>.78 and x[0,1]<.9 and np.min(x)>.035
    np.testing.assert_allclose(x@c.Y,rgb@c.Y,atol=1.e-10)
    with pytest.raises(ValueError):
        c.transfer(rgb,np.full((1,2),.1))


def test_inverse_reflection_colour_uses_only_calibration_region():
    rng=np.random.default_rng(49)
    weights=np.ones(420)
    weights[300:]=0.
    a=np.array([[.43,1.,.52],[1.,.67,.44]])
    basis=rng.uniform(.0,.12,(420,2,3))
    actual=np.einsum('nkc,kc->nc',basis,a)+.026
    ref=np.einsum('nkc,kc->nc',basis,c.transfer(a,np.array([[.34,.19],[-.26,.13]])))+.026
    out,e=c.fit(ref,actual,basis,a,weights)
    assert e['loss'][1]<.57*e['loss'][0] and out[0,0]>.14 and out[1,0]<-.09
    ref[300:]=.91
    np.testing.assert_allclose(c.fit(ref,actual,basis,a,weights)[0],out,atol=.00001)


def test_eye_score_counts_unobserved_isolated_colour_not_skin_edges():
    base=np.full((9,13,3),.08)
    mask=np.zeros(base.shape[:2])
    mask[:6,:6]=1
    img=base.copy()
    img[2,2,1]=.31
    a=c.evaluate(base,img,mask)
    assert a['excess']>.0 and a['error']>.0
    img[6:]=.44
    assert a==c.evaluate(base,img,mask)


def test_lamp_recalibration_cannot_trade_apparent_brightness_for_chroma():
    base=dict(error=.04,green=.017,tone=.026,excess=.004,balance=.008,raw=.041,light=.036)
    new=dict(base,error=.032,green=.014,excess=.0017,balance=.006)
    assert c.eligible([base,base],[new,new])
    assert not c.eligible([base,base],[dict(new,light=.041),new])
    assert not c.eligible([base,base],[new,dict(new,error=.053)])
    assert not c.eligible([base,base],[dict(new,excess=.006),dict(new,excess=.006)])
