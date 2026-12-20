"""Check independent optical coverage while every follicle remains attached."""
import numpy as np
import pytest
from scripts import hair_axes as h


def test_dual_projection_satisfies_competing_targets_at_a_grazing_angle():
    v=np.array([[-1.1,-.42,-.53],[-1.0,-.34,-.66],[-1.1,-.65,-.17]])
    rays=np.array([[.19,-.11,.978]]*3)
    rays=rays/np.linalg.norm(rays,axis=1,keepdims=True)
    front=h.projected(v,rays)
    side=np.linalg.norm(v[:,1:],axis=1)
    gains=np.array([[-.135,.35],[-.11,.24],[.081,-.16]])
    b=h.reconcile(v,rays,gains,.3)
    first=np.log(h.projected(b,rays)/front)
    last=np.log(np.linalg.norm(b[:,1:],axis=1)/side)
    assert np.all(first[:2]<-.06) and np.all(last[:2]>.14)
    assert first[-1]>.03 and last[-1]<-.056
    assert np.allclose(h.reconcile(v,rays,gains*0.,.2),v)
    assert np.all(np.sum(b*v,axis=1)>0.)
    with pytest.raises(ValueError):
        h.reconcile(v,rays,np.full_like(gains,np.nan),.1)


def test_shaft_scaling_has_bounded_girth_and_preserves_cuticle_taper():
    p=np.zeros((8,5,3),'f')
    p+=np.linspace(0.,1.,5,dtype='f')[None,:,None]*[-1.,-.52,-.46]
    r=np.full(p.shape[:2],.025,'f')*np.linspace(1.,.56,5)
    b=np.broadcast_to([-1.35,-.77,-1.67],(len(p),3))
    strength=np.linspace(0.,1.,len(p))
    q,t=h.shape(p,r,b,strength,np.ones(len(p))*.43)
    assert np.allclose(t[:,1:]/t[:,:1],r[:,1:]/r[:,:1])
    assert np.array_equal(q[:,0],p[:,0]) and np.array_equal(q[0],p[0]) and np.array_equal(t[0],r[0])
    assert np.max(np.linalg.norm(q-p,axis=2))<.8
    assert t.min()>0. and t.max()<.05


def test_a_worse_front_cannot_win_using_only_a_more_even_shadow():
    score=dict(fit=.058,held=.065,texture=.023,orientation=.12,coverage=.017)
    ok=dict(score,fit=.05785)
    assert h.nominate([score,dict(ok,fit=.062),ok],[.11,.047,.062])==2
    assert h.nominate([score,ok],[.11,.101])==0
