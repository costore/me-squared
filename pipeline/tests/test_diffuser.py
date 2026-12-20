import numpy as np
import pytest
from scripts import diffuser as d


def test_gradient_compensation_respects_flux_and_emitting_width():
    x=(np.arange(20000)+.5)/20000
    for margin in [.08,.21,.38,.49]:
        for amount in [.05,.4,.95,1.]:
            info=d.design(margin,amount)
            assert info['scale']>=1.
            assert info['boost']>1.
            field=d.apron(x,margin)
            assert np.max(abs(field-field[::-1]))<1e-12
            y=1-amount+amount*field/(1.-margin)
            assert abs(y.mean()-1.)<1e-7
            assert np.mean(y*(info['scale']*(x-.5))**2)==pytest.approx(1./12.,rel=1e-6)
            assert info['boost']*field.mean()**2==pytest.approx(1.,rel=1e-6)
    for margin,amount in [(.0,1.),(.8,1.),(.42,-.7),(.12,1.04),(.2,np.nan)]:
        with pytest.raises(ValueError):
            d.design(margin,amount)


def test_mirror_gate_requires_same_flux_and_center_and_a_true_edge_improvement():
    p=np.zeros((260,300),float)
    p[64:196,80:220]=.6
    q=p.copy()
    import cv2 as cv
    smooth=cv.GaussianBlur(q,(0,0),5)
    assert d.measured(p)['center']==pytest.approx([149.5,129.5])
    assert d.certify(p,smooth)['passes']
    for bad in [q,q*.6,np.roll(smooth,5,axis=0),smooth*1.67]:
        assert not d.certify(p,bad)['passes']
    for bad in [np.zeros_like(p),np.full_like(p,np.nan),np.dstack([p]*3)]:
        with pytest.raises(ValueError):
            d.measured(bad)
