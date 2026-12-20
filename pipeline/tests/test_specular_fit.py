import numpy as np
import pytest
from scripts.specular_fit import response,positive,glare,solve_power,spectral,grid


def test_padded_aperture_front_and_rear():
    p=np.zeros((5,3))
    d=np.tile([0.,-1.,0.],(5,1))
    d[-1,0]=.4
    card=dict(size=[.05,.15],tilt=0.,location=[0.,-.64,0.],panes=[1,1],mullion=.015)
    f=response(p,d,np.array([0,1,2,0,1]),np.ones(5),card,.28)
    assert .009<f[0]<.012 and .7*f[0]<f[1]<f[0]<f[2] and f[-1]==0.


def test_signed_detail_discourages_broad_light_and_respects_holdout():
    y,x=np.mgrid[:20,:26]
    source=np.exp(-((x-10.)/1.2)**2-(y-11.)**2/25.)
    weight=np.ones_like(source)
    weight[8:10,6:13]=0.
    one=positive(source,weight,1.)
    source[weight==0.]=54.
    np.testing.assert_allclose(one,positive(source,weight,1.))
    assert one.max()>.22
    assert positive(np.ones_like(source),weight,1.).max()<.0001


def test_exact_angular_adjoint_missing_sites():
    rng=np.random.default_rng(57)
    target=rng.random((29,36))*.27
    v=rng.uniform(.03,.23,target.shape)
    w=rng.random(target.shape)
    w[w<.23]=0.
    t=positive(target,w,.91)
    loss,grad=glare(v,t,w,.91)
    for _ in range(5):
        p=rng.normal(size=t.shape)
        delta=1.e-6
        a,b=(glare(v+k*delta*p,t,w,.91)[0] for k in (1,-1))
        assert np.isclose((a-b)/(2*delta),np.sum(grad*p),rtol=2.e-5,atol=1.e-9)
    assert abs(grad[w==0.]).max()==0.


def test_spectral_profile_always_admissible_and_paired():
    raw=np.array([[.34,.01,.4],[2.,.01,1.1],[1.3,.6,.74],[.93,.88,.95]])
    x=spectral(raw,['Sclera.R','Iris.L'])
    assert np.all(x[:2]>=.27*x[:2].max(1)[:,None]) and np.min(x[2])>=.89
    np.testing.assert_allclose(x[3],raw[3])
    assert np.max(abs(x[2]-x[2].mean()))<.15
    assert np.all(raw[0]==[.34,.01,.4])


def test_data_fit_directional_derivative_with_green_coating():
    rng=np.random.default_rng(3)
    shape=(22,24)
    mask=rng.random(shape)
    mask[mask<.24]=0.
    data=dict(origin=rng.random(shape+(3,))*.13+.09,basis=rng.random(shape+(3,4))*.04,
              w=mask,px=.83,camera=dict(gamma=.71,exposure=.21),w0=np.full((4,3),.4),
              target=rng.uniform(.21,.39,shape+(3,)),material=1,cores=np.ones(shape))
    x=rng.uniform(.1,.99,(4,3)).ravel()
    f,g=solve_power(x,data,2.e-6,4.)
    for _ in range(5):
        p=rng.normal(size=x.shape)
        d=1.e-6
        l,r=(solve_power(x+sign*d*p,data,2.e-6,4.)[0] for sign in (1,-1))
        assert np.isclose((l-r)/(2*d),g@p,rtol=.0003,atol=1.e-8)


def test_explicit_medium_limits():
    with pytest.raises(ValueError):
        grid(.02,[.1,.6,.2],.02)
    with pytest.raises(ValueError):
        grid(.28,[.71,.95,.9],.1)
    assert grid(.28,[.71,.95,.9],.015)['reflection']==.28


def test_mask_compression_does_not_change_support_or_fit():
    from scripts.specular_fit import compress
    rng=np.random.default_rng(70)
    s=(51,272)
    a=dict(origin=rng.random(s+(3,))*.28+.007,basis=rng.random(s+(3,4))*.003,
        target=rng.random(s+(3,))*.41+.12,px=.92,camera=dict(gamma=.78,exposure=.1),
        w0=np.ones((4,3)),cores=np.zeros(s),material=1,w=np.zeros(s))
    for x in [30,198]:
        a['w'][11:47,x:x+39]=1.
        a['cores'][27:43,x+12:x+27]=1.
    b=compress(a)
    assert b['w'].shape[1] < s[1]*.78
    x=rng.uniform(.1,1.2,12)
    f,g=solve_power(x,a,4.e-6,22.)
    e,h=solve_power(x,b,4.e-6,22.)
    assert abs(f-e)<1.e-10
    np.testing.assert_allclose(g,h,atol=1.e-9)
