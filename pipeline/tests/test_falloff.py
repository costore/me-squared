"""A 3D single-side regularizer, never averaging opposite hairlines."""
import numpy as np
import pytest
from scripts import falloff as f


def test_receding_profile_does_not_reverse():
    row=np.array([[3.,2.,1.8,1.2,.9,.45,.12,0.],[2.8,2.,.6,.3,.7,.93,.54,0.]])
    aim=f.decreasing(row)
    assert np.allclose(aim[0],row[0])
    assert np.allclose(aim.sum(1),row.sum(1))
    assert np.max(np.diff(aim,axis=1))<=0
    assert f.flare(row)>0 and f.flare(aim)<1.e-8


def test_invalid_mass_rejected():
    with pytest.raises(ValueError):
        f.decreasing(np.array([[1.,np.nan,.65]]))


def test_changes_leave_roots_and_unaffected_guide_untouched():
    p=np.array([[0.,0.,2.],[.35,.05,1.8],[.62,.1,1.7],[.86,.13,1.55],[1.1,.16,1.33]])
    strands=np.tile(p[None,:,:],(6,1,1))
    r=np.tile(np.linspace(.03,.003,5)[None,:],(6,1))
    factor=np.array([-.56,-.23,0.,.32,.46,.69])
    q,t=f.shape(strands,r,factor,np.zeros(6),[.77,.9,.85,.42])
    assert np.array_equal(q[:,0],strands[:,0])
    assert np.all(t>0.) and np.allclose(t[2],r[2]) and np.allclose(q[2],strands[2])
    assert np.allclose(t/t[:,0:1],r/r[:,0:1])
    before=f.projected(strands,r)
    after=f.projected(q,t)
    assert np.all(after[factor>0.]>before[factor>0.])
    assert np.all(after[factor<0.]<before[factor<0.])


def test_physical_tradeoff_requires_improved_side_and_stable_front():
    scores=[dict(fit=1.,held=1.,coverage=1.,orientation=1.,texture=1.) for k in range(4)]
    scores[1]['fit']=.94
    scores[2]['held']=1.07
    assert f.choose(scores,[1.,.95,.46,.62])==3
    with pytest.raises(f.Weak):
        f.choose(scores[:2],[1.,.99])
