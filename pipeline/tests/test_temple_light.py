"""Use measured angular response to constrain actual radiance, not only projected shaft area."""
import numpy as np
import pytest
from scripts import temple_light as m


def test_jacobian_recovers_independent_radiometric_controls_and_reports_nonlinearity():
    x=m.chart()
    assert np.max(abs(x))<.6
    rng=np.random.default_rng(17)
    base=rng.uniform(.25,.55,(14,13))
    signal=rng.normal(0.,.01,(len(x)-1,*base.shape))
    data=base+np.einsum('ij,jhw->ihw',x,signal)
    y=m.derivative(x,data)
    assert np.allclose(y,signal)
    with pytest.raises(ValueError):
        m.derivative(x[[0]*len(x)],data)


def test_direction_constraints_leave_original_hair_follicles_and_taper():
    rng=np.random.default_rng(419)
    p=rng.normal(loc=[-73,62,38],scale=[2,7,7],size=(125,1,3))+np.linspace(0,1,5)[None,:,None]*[-1,-.71,-.28]
    r=np.broadcast_to(np.array([.034,.033,.032,.029,.027]),p.shape[:2]).copy()
    area=dict(xy=np.column_stack((np.arange(len(p))%60,p[:,0,1]-40)),w=np.ones(len(p)),sign=-1)
    factors=m.blends(area,p,r)
    q,rad=m.move(p,r,factors,np.ones(8)*.85)
    assert np.max(np.linalg.norm(q-p,axis=2))<.88
    assert np.array_equal(q[:,0],p[:,0])
    assert np.allclose(rad/r,(rad/r)[:,[0]]) and rad.min()>.0
    a,b=m.move(p,r,factors,np.zeros(8))
    assert np.array_equal(a,p) and np.array_equal(b,r)
    with pytest.raises(ValueError):
        m.move(p,r,factors,np.full(8,np.nan))


def test_side_prior_is_estimated_from_its_own_angular_exposure():
    rise=np.linspace(.15,.75,22)
    disturbed=rise.copy()
    disturbed[-6:-2]-=.12
    fixed=m.gentle(disturbed)
    assert fixed[-6]>disturbed[-6] and np.min(np.diff(fixed))>=0.
    assert abs(rise[:4]-m.gentle(rise)[:4]).max()<.009


def test_the_frontal_guard_rejects_visible_poisoning_of_either_subset():
    ref=dict(fit=.07,held=.076,coverage=.067,orientation=.123,texture=.031)
    ok=dict(ref,fit=.069)
    vals=[.098,.05]
    assert m.trust(ref,ok,vals)
    assert not m.trust(ref,dict(ok,held=.082),vals)
    assert not m.trust(ref,dict(ok,coverage=.074),vals)
    assert not m.trust(ref,ok,[.098,.093])


def test_measured_solve_respects_unseen_tiles_and_jointly_reduces_observed_loss():
    rng=np.random.default_rng(94)
    x=m.chart()
    base=rng.uniform(.1,.55,(38,37))
    kernels=rng.normal(.0,.02,(8,*base.shape))
    series=base+np.einsum('ij,jhw->ihw',x,kernels)
    photo=base+.53*kernels[2]-.37*kernels[5]
    target=dict(w=np.ones_like(base),test=rng.random(base.shape)<.2,photo=photo,px=1.)
    a=m.observations(series,target)
    target['photo'][target['test']]=93.
    series[:,target['test']]=14.8
    b=m.observations(series,target)
    for left,right in zip(a,b,strict=True):
        for key in ('jacobian','desired'):
            assert np.allclose(left[key],right[key])
    fit=m.solve(a,1.)
    assert np.max(abs(fit['solution']))<=1.
    assert fit['rank']==8
    for rec in fit['errors']:
        assert rec['predicted']<rec['baseline']
    assert fit['solution'][2]>.05 and fit['solution'][5]<-.05


def test_fit_never_counts_inferred_angular_prior_as_a_camera_observation():
    x=m.chart()
    y=np.linspace(.23,.54,17)
    y[13:16]-=.12
    series=y+x[:,1,None]*np.r_[np.zeros(13),[.06,.06,.06],0.]
    a=m.profiles(series,np.full_like(series,.061),'right45')
    fit=m.solve(a,.72)
    assert all(not r['photo'] for r in fit['errors'])
    assert fit['solution'][1]>.3
    assert fit['rank']==1
    assert fit['errors'][0]['predicted']<fit['errors'][0]['baseline']
    with pytest.raises(ValueError):
        m.solve([],1.)


def test_predicted_darkening_considers_every_pair_not_only_adjacent_differences():
    x=m.chart()
    base=np.ones(12)*.47
    base[5:8]=[.46,.45,.44]
    profiles=base+x[:,2,None]*np.r_[np.zeros(6),.011,.019,np.zeros(4)]
    a=m.band_constraints(profiles)
    assert m.shadows([a],np.zeros(8))[0]==pytest.approx(.03)
    assert m.shadows([a],np.eye(8)[2])[0]==pytest.approx(.011)


def test_coverage_limits_bind_a_fit_that_prefers_darker_lateral_hair():
    x=m.chart()
    base=np.ones(14)*.47
    base[7:11]-=.03
    profiles=base+x[:,2,None]*np.r_[np.zeros(7),np.full(4,.019),np.zeros(3)]
    a=m.band_constraints(profiles)
    t=[dict(label='training',jacobian=np.eye(8),desired=-.3*np.ones(8),photo=True)]
    solution=m.refine(t,[a,a],1.,lambda v:.08+.04*v[1],.74,.85)
    v=solution['solution']
    assert solution['admissible']
    assert v[1]<-.5 and v[2]>.18
    assert solution['prior']<=.08*.741
    assert max(solution['angular'])<.0261
    assert not m.refine(t,[a,a],1.,lambda v:.08,.6,.78)['admissible']
