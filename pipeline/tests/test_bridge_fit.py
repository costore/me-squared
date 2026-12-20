import numpy as np
import pytest
from scripts import bridge_fit as b


def test_train_only_width_and_displacement_of_curved_wire_section():
    d=np.linspace(-12.,12.,97)
    t=np.linspace(0,1,80)[:,None]
    blank=.61+.058*t
    def smooth(u):
        return .045+(blank-.045)/(1.+np.exp(-u/.351))
    raw=smooth(abs(d)-3.95)
    goal=smooth(abs(d+.72*np.sin(t*np.pi))-3.95-.58*np.sin(t*np.pi))
    hold=np.arange(80)%4==1
    q=b.align(raw,goal,d,hold)
    assert -.93<q['offset'][40]<-.48 and .075<q['log_width'][40]<.215
    assert q['residual'][1]<.36*q['residual'][0]
    goal[hold]=.999
    z=b.align(raw,goal,d,hold)
    np.testing.assert_allclose(z['offset'],q['offset'])
    assert np.max(np.abs(q['offset'][[0,-1]]))<1e-6


def test_preserve_welded_endpoints_and_shank_orientation():
    t=np.linspace(0,1,40)
    a=np.arange(18)*2*np.pi/18
    p=np.c_[t*18.,np.sin(t*np.pi),t*t]
    v=p[:,None,:]+np.stack([a*0,-.69*np.cos(a),-.86*np.sin(a)],axis=1)
    motion=np.column_stack([.142*np.sin(t*np.pi),.16*np.sin(t*np.pi)])
    q,info=b.modify(v,motion,[1.,1.,.11,-.08,.93])
    np.testing.assert_allclose(q[[0,-1]],v[[0,-1]],atol=1e-8)
    assert info['safe'] and info['maximum_mm']<.45 and info['min_area']>.68
    assert q[20,:,1].mean()<v[20,:,1].mean()-.1 and np.ptp(q[20,:,1])>1.50
    with pytest.raises(ValueError):
        b.modify(v,motion*12,[1.,1.,.11,-.08,.93])


def test_bridge_error_penalizes_wrong_gauge_even_if_centred():
    d=np.linspace(-10.,10.,81)
    y=np.where(np.abs(d)<4.3,.014,.55)
    x=np.where(np.abs(d)<3.5,.014,.55)
    raw=np.tile(x,(56,1))
    goal=np.tile(y,(56,1))
    mask=np.arange(len(raw))%3==1
    test=b.grade(goal,raw,d,mask)
    assert test['edge']>.025 and test['loss']>.02
    raw[~mask]=0.
    assert b.grade(goal,raw,d,mask)==test
    assert b.grade(goal,goal,d,mask)['loss']<1.e-8


def test_gloss_without_better_outline_cannot_qualify():
    orig=dict(loss=.25,edge=.17,outline=.15,raw=.09,gloss=.06,pigment=.058,shadow=.053)
    passed=dict(orig,loss=.21,raw=.081,edge=.146,outline=.118,gloss=.046,shadow=.052)
    bad=dict(orig,loss=.20,raw=.081,edge=.19,outline=.18,gloss=.04)
    assert b.preferred(orig,passed)
    assert not b.preferred(orig,bad)
    assert not b.preferred(orig,dict(passed,shadow=.064))
    assert b.choose([dict(fit=z) for z in (orig,bad,passed)])==2


def test_bridge_clipping_requires_verification_of_each_section():
    info=dict(maximum_mm=.135,min_cos=.98,min_area=.85,max_area=1.17,clearance_mm=3.02,safe=True)
    assert b.safe(info)
    assert not b.safe(dict(info,clearance_mm=.082))
    assert not b.safe(dict(info,min_area=.078))


def test_rank_gives_cast_shadow_a_comparable_relative_weight_on_small_signals():
    base=dict(loss=.36,edge=.18,outline=.14,raw=.098,gloss=.06,pigment=.056,shadow=.06)
    a=dict(base,loss=.253,raw=.079,shadow=.0605)
    z=dict(a,loss=.257,shadow=.0538)
    assert b.choose([dict(fit=k) for k in (base,a,z)])==2
