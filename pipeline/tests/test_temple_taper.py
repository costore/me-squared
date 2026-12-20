"""Local width distribution, projected coverage and optical safeguards for side hair."""
import numpy as np
import pytest
from scripts import temple_taper as t


def sample():
    r=np.array([.024,.05,.05,.05,.05])[:,None]*np.linspace(1.,.2,5)[None]
    p=np.zeros((*r.shape,3))
    p[:,:,0]=-55.-np.linspace(0,1.,5)
    p[:,:,1]=t.OPT['centre_mm']-np.linspace(0,.5,5)
    p[:,:,2]=-np.linspace(0,.25,5)
    p[2,:,1]+=32
    d=np.array([-3.,-3.,-3.,-28.,-3.])
    w=np.array([1.,1.,1.,1.,0.])
    return p.astype('f'),r.astype('f'),d,w


def test_roots_fixed_with_real_radii_and_deliberate_lateral_falloff():
    p,r,d,w=sample()
    qp,tr=t.apply(p,r,d,w,[0.,0.,0.,0.])
    assert np.array_equal(p,qp) and np.array_equal(r,tr)
    q,s=t.apply(p,r,d,w,[.52,.35,.14,.15])
    assert np.array_equal(q[:,0],p[:,0])
    assert np.array_equal(q[-1],p[-1]) and np.array_equal(s[-1],r[-1])
    assert s[0,0]>r[0,0] and s[1,0]<r[1,0]
    assert np.allclose(s[1]/s[1,0],r[1]/r[1,0])
    assert q[1,-1,0]<p[1,-1,0]
    assert np.max(np.abs(s[2:]-r[2:]))<.001
    assert np.all(s>0.) and np.max(np.linalg.norm(p-q,axis=2))<=t.OPT['max_shift_mm']+1.e-5
    for bad in ([1,.6,np.nan,1.],[2.,1.,1.,1.],[0.]):
        with pytest.raises(ValueError):
            t.apply(p,r,d,w,bad)


def test_blurred_or_overdarkened_side_cannot_win():
    full=dict(shadow=.011,shoulder=.016,tip=.029,island=.029/.016)
    new=dict(shadow=.012,shoulder=.017,tip=.025,island=.025/.017)
    photo=dict(fit=.054,held=.052,orientation=.09,coverage=.081,texture=.01)
    pair=[photo,photo]
    assert t.passed(pair,[[full,new],[full,new]])
    for key,bad in dict(shadow=.022,shoulder=.009,tip=.012,island=1.91).items():
        assert not t.passed(pair,[[full,new],[full,dict(new,**{key:bad})]])
    assert not t.passed([photo,dict(photo,orientation=.15)],[[full,new],[full,new]])


def test_photographic_width_correction_has_bounded_sign_and_preserves_geometry():
    p,r,d,w=sample()
    evidence=np.asarray([.36,-.41,0.,.68,-.48])
    s=t.grade(r,evidence,w,.44)
    assert (s[:2]>0.).all() and s[0,0]>r[0,0] and s[1,0]<r[1,0]
    assert np.array_equal(s[-1],r[-1])
    assert np.max(s/r)<1.18 and np.min(s/r)>.84
    assert np.array_equal(t.grade(r,evidence,w,0.),r)
    for wrong in [evidence[:4],evidence*np.nan]:
        with pytest.raises(ValueError):
            t.grade(r,wrong,w,.4)


def test_candidate_selection_rejects_unregistered_hair_and_wrong_indices():
    assert t.choice(dict(index=2,passes=True),dict(index=2),4)==2
    assert t.choice(dict(index=1,passes=False),dict(index=1),3)==1
    for j in [0,4,6]:
        with pytest.raises(ValueError):
            t.choice(dict(index=j,passes=True),dict(index=j),4)
    with pytest.raises(ValueError):
        t.choice(dict(index=1,passes=True),dict(index=2),4)
    with pytest.raises(t.f.Weak):
        t.choice(dict(index=None,passes=False),dict(index=None),4)


def test_one_small_frontal_regression_is_not_excused_by_better_side_views():
    front=dict(fit=.06393216065,held=.076902,orientation=.2047,coverage=.032061,texture=.013106)
    other=dict(fit=.0648543529,held=.077148,orientation=.2057,coverage=.032068,texture=.013396)
    full=dict(shadow=.011,shoulder=.016,tip=.029,island=.029/.016)
    new=dict(shadow=.012,shoulder=.017,tip=.025,island=.025/.017)
    assert not t.passed([front,other],[[full,new],[full,new]])
