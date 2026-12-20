import numpy as np
import pytest
from scripts import beard_lustre as b


def test_signed_tail_ignores_missing_values_and_detects_white_streaks():
    rng=np.random.default_rng(688)
    a=.35+rng.normal(scale=.013,size=(80,65))
    ref=a.copy()
    ref[11:40,19]+=.154
    hot=a.copy()
    hot[11:40,19]+=.54
    ok=np.ones_like(a)
    ok[:,30:]=0
    actual=b.distribution(ref,ok,1.)
    assert actual['bright']>0 and actual['bright']<.015 and actual['positive'][-1]>.088
    base=b.distribution(a,ok,1.)
    much=b.distribution(hot,ok,1.)
    assert b.error(actual,much)>b.error(actual,base)>b.error(actual,actual)==0.
    assert b.excess(actual,much) and not b.excess(actual,actual)
    hot[:,30:]=1.
    assert b.distribution(hot,ok,1.)==much
    with pytest.raises(ValueError):
        b.distribution(a,ok*0.,1.)


def test_light_limits_are_regional_and_fall_back_to_base_for_unsupported_roots():
    n=6
    w=np.array([[0,0,0,0,0,1],[1,0,0,0,0,0],[0,1,0,0,0,0],
                [0,0,0,0,1,0],[0,0,1,.2,0,0]],float)
    r=np.full((n,9),.043)
    c=np.full(n,.06)
    a,x=b.return_light(r,c,w,np.full(n,.85),np.ones(n),[.96,.87,.72,1.52,1.29,.34])
    assert x[0]>x[1]>x[2]>x[3]>x[4]==x[5]==.06
    assert a[0,0]>a[2,0]>a[3,0]>a[4,0]==a[5,0]
    assert a.max()<.076
    _,soft=b.return_light(r,c,w,np.full(n,.85),np.zeros(n),[.96,.87,.72,1.52,1.29,.34])
    assert soft[0]<x[0] and soft[2]<x[2] and np.all(soft>=c)
    with pytest.raises(ValueError):
        b.return_light(-r,c,w,np.full(n,.85),np.ones(n),[.96,.87,.72,1.52,1.29,.34])


def test_intrinsic_shaft_strength_comes_from_local_excess_and_held_areas_are_neutral():
    w=np.ones((62,85))
    w[:,38:]=0.
    y=np.arange(21,40)
    xy=np.array([np.column_stack([np.full_like(y,u),y]) for u in [21,31,62]])
    photo=np.full(w.shape,.31)
    flash=photo.copy()
    photo[:,21]+=.21
    flash[:,[21,31,62]]+=.27
    score=b.support(xy,photo,flash,w,1.)
    assert .36<score[0]<1. and score[0]>score[1] and score[2]==0.
    photo[:,38:]=.92
    np.testing.assert_allclose(b.support(xy,photo,flash,w,1.),score)


def test_choice_observes_only_fit_and_gates_worst_segment():
    profile=lambda k,hot=False:dict(score=k,overshot=hot)
    rows=[dict(fit=profile(.4),held=profile(.44)),dict(fit=profile(.34),held=profile(.35)),
          dict(fit=profile(.319,True),held=profile(.21))]
    assert b.choose(rows)==1 and b.safe(rows[0],rows[1])
    rows[1]['held']['overshot']=True
    assert b.choose(rows)==1 and not b.safe(rows[0],rows[1])
