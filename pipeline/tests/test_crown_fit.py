import numpy as np
import pytest
from scripts.crown_fit import exposure,reform,attachment,feature,mask_reserve,winner


def test_out_of_frame_and_occipital_roots_stay_hidden():
    n=np.array([[0.,0.,1.],[0.,0.,-1.],[1.,0.,0.],[0.,-1.,0.]])
    view=np.tile([0.,0.,1.],(4,1))
    a=exposure(n,view,np.array([1.,1.,1.,0.]))
    assert np.allclose(a[:2],[1.,0.]) and a[3]==0.
    assert .9<a[2]<=1.


def controls():
    x=np.linspace(0.,1.,5)
    p=np.tile(np.array([x,x*.25,x*2.]).T,(16,1,1))
    w=np.linspace(.062,.02,5)*np.ones((16,5))
    n=np.tile([.0,.0,1.],(len(p),1))
    return p,w,n


def test_variation_preserves_follicle_tapers_and_bounded_length():
    p,r,n=controls()
    base=np.zeros(len(p))
    active=np.ones(len(p))
    active[:4]=0.
    for params in [dict(trim=.42),dict(tilt=.42),dict(scale=-.43),dict(jitter=.24),dict(pearl=.092),dict(spread=.47)]:
        q,w,c=reform(p,r,base,n,active,np.ones_like(active),params,92)
        assert q.shape==p.shape and w.shape==r.shape
        np.testing.assert_allclose(p[:4],q[:4])
        np.testing.assert_allclose(p[:,0],q[:,0])
        np.testing.assert_allclose(w[:4],r[:4])
        assert np.all(c[:4]==0.) and c.max()<=.3
        assert np.min(w)>0. and np.all(w<=.065)
        assert np.all(w[:,0]>=w[:,-1])
        assert np.min(q[:,-1,2])>.6
        assert np.any(q!=p) or np.any(w!=r) or np.any(c!=base)


def test_attachment_does_not_move_the_hairline():
    p,r,n=controls()
    revised=p.copy()
    revised[[2,3],0]+=.04
    revised[6,4,2]=-.1
    assert not attachment(p,revised,dict(after=dict(submerged_tips=1,unattached=0)))
    assert attachment(p,p,dict(after=dict(submerged_tips=0,unattached=0)))


def test_no_leak_from_validation_to_orientation_and_power():
    rng=np.random.default_rng(87)
    x=rng.uniform(.08,.85,(85,142,3)).astype('f')
    held=mask_reserve(x.shape[:2],1.,9.)
    a=feature(x,~held,1.)
    x[held]=.0
    b=feature(x,~held,1.)
    np.testing.assert_allclose(a,b,atol=1.e-6)
    assert a.shape[:2]==held.shape and a.shape[2]>9
    assert .13<held.mean()<.27


def test_fit_accepts_only_when_holdouts_improve_and_outer_boundary_survives():
    a=dict(score=.25,edge=.16,profile=.13,shift=.03,orientation=.4)
    b=dict(a,score=.21,edge=.12,profile=.12)
    assert winner(dict(fit=a,held=a),dict(fit=b,held=b))
    assert not winner(dict(fit=a,held=a),dict(fit=b,held=a))
    assert not winner(dict(fit=a,held=a),dict(fit=b,held=dict(b,profile=.18)))


def test_support_spans_both_sides_of_geometric_outline():
    from scripts.crown_fit import outline
    visible=np.zeros((120,164),bool)
    visible[35:,24:141]=True
    region=np.zeros_like(visible,dtype='f')
    region[34:72,24:141]=1.
    a,b=outline(visible,region,1.)
    assert a[34,72]>.95 and a[49,72]>.75 and a[8,72]==0.
    assert b[34,72]>.75 and b[80,72]<.11
    assert a[107,60]==0.


def test_identical_held_samples_ignore_training_pixels():
    from scripts.crown_fit import evaluate
    rng=np.random.default_rng(67)
    a=rng.random((53,68,3)).astype('f')
    weights=np.ones(a.shape[:2],'f')
    reserve=mask_reserve(a.shape[:2],1.,7.)
    b=a.copy()
    b[~reserve]*=.8
    v=evaluate(a,b,weights,weights,reserve,1.)
    assert v['held']['score']==0. and v['fit']['score']>.03
    assert v['fit']['shift']>0. and v['fit']['edge']>.02


def test_taper_interpolation_does_not_create_negative_or_lifted_roots():
    from scripts.crown_fit import extrapolate
    p,r,n=controls()
    q=p.copy()
    q[:,-1,1]+=1.
    c=np.full(len(p),.02)
    pose=(p,r,c)
    changed=(q,r*.37,c*0.)
    v,w,d=extrapolate(pose,changed,1.44,1.25)
    np.testing.assert_allclose(v[:,0],p[:,0])
    assert np.all(w/r>.28) and np.min(d)>=0.
    assert np.max(abs(v-q))<.51


def test_topology_gate_not_pixel_error_alone():
    from scripts.crown_fit import reliable
    a=dict(score=.25,edge=.16,profile=.13,shift=.03,orientation=.4)
    b=dict(a,score=.19,edge=.14,profile=.12)
    f=dict(dino=[.061,.061],aligned=[.91,.91],regional=np.array([[.14],[.14]]),delta_e=np.array([[4.2],[4.21]]))
    start,end=dict(fit=a,held=a),dict(fit=b,held=b)
    trial=dict(selected=dict(safe=True),pass_held=True)
    assert reliable(start,end,trial,f)
    assert not reliable(start,end,dict(trial,selected=dict(safe=False)),f)
    assert not reliable(start,end,dict(trial,pass_held=False),f)
    assert not reliable(start,end,trial,dict(f,dino=[.06,.07]))
