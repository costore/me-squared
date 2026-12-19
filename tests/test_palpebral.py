import numpy as np
import pytest
from scripts import palpebral as pp


def test_registered_ids_match_the_footprint_and_separate_tissues():
    a=np.zeros((63,91,3),'f')
    a[:,2:22,0]=1.
    a[:,22:51,1]=1.
    a[:,51:58,2]=1.
    b=a.copy()
    b[:,2:22,0]=.93
    b[:,51:58,2]=0.
    b[:,51:58,1]=1.
    parts=pp.support(a,b)
    assert np.mean(parts['film'])==pytest.approx(7/91)
    assert np.mean(parts['skin'])==pytest.approx(20/91)
    assert np.mean(parts['globe'])==pytest.approx(29/91)
    assert not parts['lash'].any()
    b[:,3:12]=0.
    assert np.mean(pp.support(a,b)['lash'])==pytest.approx(9/91)
    with pytest.raises(ValueError):
        pp.support(a,b[1:])


def test_photometric_contours_do_not_regress_on_either_lid():
    a=dict(held=1.,fit=1.,R=1.,L=1.,excess=1.,inner=1.,edge=1.)
    b=dict(a,held=.89,fit=.94,R=.94,L=.93,excess=.83,edge=.92)
    assert pp.improves(a,b)
    for name in a:
        assert not pp.improves(a,dict(b,**{name:1.17}))
