import pytest
from scripts import limbal_tint as lt
import numpy as np


def test_tint_is_continuous_and_uses_local_physical_support():
    x=np.linspace(-.5,1.5,601)
    shape=lt.OPT['profiles']['narrow']
    result=lt.envelope(x,shape)
    assert result.shape==(len(x),3)
    assert np.allclose(result[x<0],shape[1:])
    assert np.allclose(result[x>shape[0]],1.)
    assert np.min(np.diff(result,axis=0))>=-1e-6
    with pytest.raises(ValueError):
        lt.envelope(x,[0.,-.5,.4,.3])


def test_lens_preserves_tone_on_both_sides_and_texture():
    frame=dict(edge=14.,reversal=6.,outer=35.,inner=6.)
    prev=dict(arcs={k:frame for k in ['inner','outer','bottom']},detail=1.,iris_mae=0.,tint=0.,changes=0.,
              pupil=dict(glint=.032,dark=.068))
    change=dict(edge=7.,reversal=1.,outer=33.,inner=6.)
    new=dict(prev,arcs={k:change.copy() for k in prev['arcs']})
    assert lt.guard(prev,new)['approved']
    assert not lt.guard(prev,dict(new,detail=.76))['approved']
    assert not lt.guard(prev,dict(new,changes=3.))['approved']
    assert not lt.guard(prev,dict(new,pupil=dict(glint=.11,dark=.0)))['approved']
    new['arcs']['inner']['outer']=20.
    assert not lt.guard(prev,new)['approved']
