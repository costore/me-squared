import numpy as np
import pytest
from scripts import nasal_chart as n


def test_chart_banks_overlap_without_doubling_normal_effect():
    a=np.array([0.,0.,.5,.7,.5,1.])
    b=np.array([0.,1.,.7,.4,1.,1.])
    w,mix=n.fuse(a,b)
    assert np.all(w==np.maximum(a,b))
    assert np.all((mix>=0)&(mix<=1))
    assert mix[1]==1.
    assert mix[-1]==0.
    assert not np.any((a==0.) & ((1-mix)*w>0.))
    assert not np.any((b==0.) & (mix*w>0.))
    with pytest.raises(ValueError):
        n.fuse(a,b+1)


def test_distortion_aware_selection():
    assert n.value(.82,.914)>n.value(.98,.61)
    with pytest.raises(ValueError):
        n.value(.35,1.06)
