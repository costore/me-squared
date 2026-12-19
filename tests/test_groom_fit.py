import numpy as np
import pytest
from scripts.groom_fit import compose, descriptor, choose, silver_fraction, OPT


def test_preserves_covered_roots_and_uses_bounded_diameters():
    p=np.zeros((3,6,3),'f')
    p[:,:,2]=np.arange(6)
    u=p.copy()
    u[:,:,0]+=.08
    r=np.full((3,6),.029,'f')
    pair=(p,r),(u,1.2*r)
    alpha=np.array([0.,.66,1.])
    pale=np.array([.25,.5,.3])
    raw=compose(pair,pale,alpha,np.ones(3),np.zeros_like(p),
                dict(gauge=1.5,motion=1.,silver=.6,wander=0.,length=1.),.054)
    x,t,a=raw
    np.testing.assert_equal(p[0],x[0])
    np.testing.assert_equal(r[0],t[0])
    assert a[0]==.25 and a[2]>.3 and a.max()<=1.
    assert np.all(t<=.054)
    assert .04<x[1,0,0]<x[2,0,0]
    assert t[2,0]>t[1,0]>t[0,0]
    assert p[2,0,0]==0.


def test_positive_luminance_aligned_guide_is_the_only_pale_candidate():
    xy=np.array([[[10.,y] for y in range(15,31)],
                 [[x,24.] for x in range(5,21)],
                 [[25.,y] for y in range(15,31)]],'f')
    score=np.zeros((44,44),'f')
    score[11:34,10]=.069
    d=np.zeros((44,44,2),'f')
    d[:,:,1]=1.
    est=silver_fraction(score,d,xy,.011,.057)
    assert est[0]>.84
    np.testing.assert_allclose(est[1:],0.,atol=1.e-6)


def test_descriptor_penalizes_gloss_drift_noise_and_double_edges():
    h,w=105,160
    a=np.zeros((h,w,3),'f')+[.42,.29,.16]
    a[:,2::4,:]*=.43
    a=a.astype('f')
    m=np.ones((h,w),'f')
    m[:8]=0.
    b=a.copy()
    b[:1]=0.
    s=descriptor(a,a,m,1.)
    assert s['loss']<1.e-5
    assert descriptor(a,b,m,1.)['loss']<.005
    assert descriptor(a,a*[1.,.78,1.28],m,1.)['loss']>.1
    assert descriptor(a,np.roll(a,2,1),m,1.)['loss']>.24
    assert descriptor(a,np.clip(a+np.random.default_rng(21).normal(0,.04,a.shape),0,1),m,1.)['loss']>.053
    with pytest.raises(ValueError):
        descriptor(a,a,m*0.,1.)


def test_screen_has_control_does_not_select_unsafe_rows_or_reuse_it_as_trial():
    spec=[dict(index=0,safe=True,train={'loss':.367}),
          dict(index=1,safe=True,train={'loss':.389}),
          dict(index=2,safe=False,train={'loss':.25}),
          dict(index=3,safe=True,train={'loss':.37})]
    assert choose(spec)==3
    with pytest.raises(ValueError):
        choose(spec[:1])
    for key in ['beard','brows','scalp']:
        assert len(OPT[key]['probes'])>=6
