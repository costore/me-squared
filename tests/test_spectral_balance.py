"""Checks for differential refitting of the actual Cycles lamp bank."""
import cv2 as cv
import numpy as np
import pytest
from scripts.spectral_balance import colour, patch_cost, fit_loss, select, rebalance, single_score


def gradient(f, x, tol=3e-7):
    e,g=f(x)
    assert np.isfinite(e) and g.shape==x.shape
    for i in range(x.size):
        d=np.zeros_like(x)
        d.flat[i]=1e-6
        value=(f(x+d)[0]-f(x-d)[0])/(2.e-6)
        assert value==pytest.approx(g.flat[i],abs=tol,rel=2.e-5)


def test_colour_matches_lab_and_adjoint_at_highlights_and_shadows():
    c=np.array([[.019,.027,.032],[.751,.456,.286],[.80,.915,.683],[1.,1.,1.]])
    lab,adjoint=colour(c)
    goal=cv.cvtColor(c[None].astype('f'),cv.COLOR_RGB2Lab)[0]
    assert np.max(abs(lab*100.-goal))<.25
    deriv=np.arange(12).reshape(-1,3)*.31+.41
    gradient(lambda x:(np.sum(deriv*colour(x)[0]),colour(x)[1](deriv)),c)


def test_spatial_block_cost_uses_only_observed_training_pixels():
    d=np.random.default_rng(851).normal(0,.036,(8,3))
    idx=np.array([0,3,0,1,1,1,5,5])
    w=np.arange(8)/28.
    f=lambda x:patch_cost(x,w,idx,.032)
    gradient(f,d)
    assert np.allclose(f(d)[1][0],0.)
    # Whole-image averages would hide opposing casts.
    x=np.array([[.1,.0,.0],[-.1,.0,.0]])
    assert patch_cost(x,np.ones(2)/2,np.arange(2),.05)[0]>patch_cost(
        x,np.ones(2)/2,np.zeros(2,dtype=int),.05)[0]


def test_fit_gradient_covers_power_white_balance_gamma_and_shadow():
    n,m,k=21,4,6
    u=np.linspace(-1.,1.,17)
    q=n+m*len(u)
    rng=np.random.default_rng(124)
    d=dict(points=np.ones(n)/n,tile=np.arange(n)//4,district=np.arange(n)//9,
           arc_weight=rng.uniform(.3,1.,(m,len(u))),u=u,
           fixed=rng.uniform(.085,.65,(q,3)),field=rng.uniform(.01,.09,(q,3,k)),
           reference=rng.uniform(.03,.94,(q,3)))
    d['lab']=colour(d['reference'][:n])[0]
    x=rng.normal(.01,.037,k*3+1)
    gradient(lambda p:fit_loss(p,d,dict(exposure=.11,gamma=.71),.024,.00004),x)


def test_lamp_refit_preserves_positive_radiance_and_is_neutral_at_zero():
    q=np.zeros((4,3))
    assert np.allclose(rebalance(q)[0],1.)
    q[0,0]=np.log(.8)
    q[1,1:]=.11,-.044
    scale,adj=rebalance(q)
    assert scale.min()>0. and np.allclose(scale[0],.8)
    gradient(lambda p:(rebalance(p)[0].sum(),rebalance(p)[1](np.ones_like(q))),q)


def test_selection_does_not_trade_a_missing_shadow_or_clipped_skin_for_tint():
    base=dict(lab=3.6,absolute=.032,shadow=.115,clip=.011,tone=.016,broad=.021,colour=.008)
    bad=dict(base,lab=2.6,shadow=.14)
    blown=dict(base,clip=.036,lab=2.6)
    good=dict(base,lab=3.35,shadow=.116,absolute=.031)
    assert select(base,[bad,good,blown])==good
    assert select(base,[bad,blown]) is None


def test_held_colour_is_independent_of_training_blocks():
    y,x=np.indices((54,102))
    a=np.full((*x.shape,3),.61,'f')
    b=a.copy()
    b[x%4==0]=.45
    w=np.ones(x.shape,'f')
    assert single_score(a,b,(x%4!=0)*w)['lab']==pytest.approx(0.)
    assert single_score(a,b,w)['lab']>2.


def test_accepts_only_measured_colour_gain_without_eye_or_reference_loss():
    from scripts.spectral_balance import approved
    base=dict(lab=3.6,absolute=.032,shadow=.115,clip=.011,tone=.016,broad=.021,colour=.008)
    good=dict(base,lab=3.35,shadow=.116,absolute=.031)
    features=dict(dino=[.054,.0541],aligned=[.91,.9065],delta_e=np.array([[3.6,5.],[3.49,5.]]))
    assert approved(base,good,features,[21.,21.4])
    assert not approved(base,good,features,[21.,24.])
    assert not approved(base,good,dict(features,aligned=[.91,.85]),[21.,20.])
    assert not approved(base,good,dict(features,delta_e=np.array([[3.6,5.],[3.65,5.]])),[21.,20.])


def test_bad_emitter_layout_is_not_reused(tmp_path,monkeypatch):
    from scripts import spectral_balance as sb
    from scripts.common import write
    monkeypatch.setattr(sb,'WORK',tmp_path)
    monkeypatch.setattr(sb,'EXPOSURES',tmp_path)
    write(tmp_path/'lights.json',dict(blocks=[[0]],original=[dict(energy=2.)],emitters=[{}]))
    np.testing.assert_allclose(sb.identify([dict(energy=2.)]),[[1.,1.,1.],[0.,0.,0.]])
    with pytest.raises(ValueError,match='layout'):
        sb.identify([dict(energy=1.)])
