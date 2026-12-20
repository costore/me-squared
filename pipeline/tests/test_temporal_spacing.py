"""Transfer projected shaft coverage between existing hair fibres, preserving the roots."""
import numpy as np
import pytest
from scripts import temporal_spacing as t


def test_preserves_original_root_and_scatter_and_never_adds_hair():
    n=1300
    d=np.linspace(-49.,9.,n)
    p=np.zeros((n,5,3),'f')
    p[:,0,1]=62.
    p[:,0,2]=d
    p[:,1:]=p[:,0:1]+np.linspace(.25,1.,4)[:,None]*[-1.13,-.56,-.25]
    r=np.full((n,5),.019,'f')*np.linspace(1.,.79,5,dtype='f')
    r[d>-8]*=2.7
    mode=[.6,.37,.24,.15,.09]
    weights=t.coefficients(p,r,d,np.zeros(n),np.ones(n))
    q,a=t.variant(p,r,weights,mode)
    assert np.array_equal(p[:,0],q[:,0]) and np.isfinite(a).all() and np.all(a>0.)
    assert q.shape==p.shape and a.shape==r.shape
    assert a.max()<=.0586
    before=(d<-15)&(d>-22)
    tip=(d<-1)&(d>-8)
    assert a[before].mean()>r[before].mean()*1.08
    assert a[tip].mean()<r[tip].mean()
    assert np.max(np.linalg.norm(q-p,axis=2))<.4
    v,b=t.variant(p,r,weights,[0,0,0,0,0])
    assert np.array_equal(v,p) and np.array_equal(b,r)


def test_bald_patch_must_shrink_without_adding_shadows_or_stripping_the_hairline():
    a=dict(island=1.82,shadow=.012,shoulder=.023,tip=.042)
    b=dict(island=1.47,shadow=.007,shoulder=.026,tip=.038)
    assert t.optical(a,b)
    assert not t.optical(a,dict(b,shadow=.026))
    assert not t.optical(a,dict(b,tip=.026))
    assert not t.optical(a,dict(b,island=1.84))


def test_picks_using_only_the_photo_fit_then_checks_independent_render_and_all_angles():
    a=dict(fit=.062,held=.074,coverage=.033,texture=.014,orientation=.18)
    b=dict(a,fit=.061,held=.081)
    c=dict(island=1.82,shadow=.012,shoulder=.023,tip=.042)
    d=dict(island=1.47,shadow=.007,shoulder=.026,tip=.038)
    assert t.choose([a,b],[c,d])==1
    assert not t.passed([a,b],[[c,d],[c,d]])
    assert t.passed([a,dict(b,held=.0741)],[[c,d],[c,d]])
    with pytest.raises(ValueError):
        t.passed([a,b],[[c,d]])
