"""Ray preservation alone cannot distinguish two chin profiles. Require relit shading evidence."""
import numpy as np
import pytest
from scripts import mentum as m
from scripts.camera import Camera


def camera():
    return Camera(1280,1707,[.07,.16,-.03,0.,3.,430.,1858.])


def test_chin_field_leaves_lips_inner_mouth_and_back_in_place_and_preserves_projection():
    cam=camera()
    v=np.array([[0.,-46.,109.],[2.,-49.,108.],[0.,-29.,111.],[8.,-43.,93.],
                [1.,-49.,-58.],[38.,-41.,100.],[0.,-74.,104.],[0.,-47.,108.]])
    active=np.ones(len(v),bool)
    active[-1]=False
    basis,rays=m.field(v,cam,active)
    assert np.all(basis[:2].sum(1)>1.) and not np.any(basis[2:])
    np.testing.assert_allclose(np.linalg.norm(rays,axis=1),1.,atol=1.e-6)
    coef=np.linspace(-.13,.1,basis.shape[1])
    u=m.pose(basis,rays,coef)
    assert np.linalg.norm(u[:2])>1.e-3
    np.testing.assert_array_equal(u[2:],np.zeros((6,3)))
    np.testing.assert_allclose(cam.project(v+u),cam.project(v),atol=3.e-7)
    with pytest.raises(ValueError):
        m.pose(basis,rays,np.ones_like(coef)*.9)


def test_both_sides_have_independent_coefficients_and_no_implicit_symmetry():
    v=np.array([[-9.,-46.,108.],[9.,-46.,108.]])
    b,r=m.field(v,camera())
    assert np.linalg.matrix_rank(b)==2
    assert np.max(abs(b[0]-b[1]))>.41
    m1=m.pose(b,r,b[0]*.075)
    assert np.linalg.norm(m1[0])>1.25*np.linalg.norm(m1[1])


def test_symmetric_signed_trial_measures_the_same_control_at_each_index():
    n=len(m.OPT['centres_mm'])
    trials=m.chart(n,.21)
    assert trials.shape==(1+2*n,n)
    np.testing.assert_array_equal(trials[0],np.zeros(n))
    np.testing.assert_array_equal(trials[1::2],-trials[2::2])
    np.testing.assert_array_equal(trials[1::2],np.eye(n)*.21)
    with pytest.raises(ValueError):m.chart(3,.0)


def test_bad_camera_or_cage_is_rejected_before_render(tmp_path):
    cam=camera()
    xyz=np.array([[-3.,-44.,107.],[2.,-43.,107.],[2.,-49.,108.],[-3.,-49.,108.]])
    quad=np.array([[0,1,2,3]])
    motion=np.zeros_like(xyz)
    assert m.check_displacement(xyz,quad,cam,motion)['worst_px']==0.
    motion[0,2]=-.25
    with pytest.raises(ValueError,match='projection'):
        m.check_displacement(xyz,quad,cam,motion)
    direction=xyz[0]-cam.origin
    motion[0]=direction/np.linalg.norm(direction)*.47
    xyz[1]=xyz[0]+[.1,0.,.0]
    with pytest.raises(ValueError,match='slope'):
        m.check_displacement(xyz,quad,cam,motion)


def test_region_is_limited_to_closure_and_chin():
    ann=dict(lip_lower=[[420,690],[532,720],[622,690]])
    view=dict(ann=ann,row=dict(face_width_px=710.),rgb=np.zeros((984,1012,3),'u1'))
    box,w,h=m.region(view)
    a,b,c,d=box
    assert a>0 and b>0 and c<1012 and d<984
    assert w.shape==h.shape==(d-b,c-a)
    assert np.max(w[:22])==0. and np.max(w[-22:])==0. and w[795-b,523-a]==1.
    assert .15<np.average(h,weights=w)<.25
    assert not w[701-b,512-a]


def synthetic():
    y,x=np.mgrid[:90,:120]
    plates=np.full((5,90,120),.4,'f')
    a=.14*np.sin(x/21.)*np.cos(y/24.)
    b=.09*np.cos((x+y)/19.)
    coef=np.array([.115,-.147])
    eps=m.OPT['epsilon_mm']
    plates[1]+=a*eps
    plates[2]-=a*eps
    plates[3]+=b*eps
    plates[4]-=b*eps
    goal=plates[0]+a*coef[0]+b*coef[1]
    w=np.ones_like(plates[0])
    held=(x//10+2*(y//10))%5==2
    return goal,plates,w,held,coef


def test_recovery_uses_paired_response_and_ignores_blind_tiles():
    goal,plates,w,held,coef=synthetic()
    values,stats=m.solve(goal,plates,w*(~held),1.)
    np.testing.assert_allclose(values,coef,atol=.023)
    assert stats['predicted']<stats['original']*.24
    plates[:,held]=1.
    alt,_=m.solve(np.where(held,0.,goal),plates,w*(~held),1.)
    np.testing.assert_allclose(alt,values,atol=1.e-8)
    with pytest.raises(ValueError,match='paired'):
        m.solve(goal,plates[:-1],w,1.)
    with pytest.raises(ValueError,match='response'):
        m.solve(goal,plates*0.+.5,w,1.)


def test_verification_uses_disjoint_pixels_for_each_filter_scale():
    goal,plates,w,h,_=synthetic()
    a=m.measure(goal,plates[0],w,h,1.)
    b=m.measure(np.where(h,goal*.9,goal),plates[0],w,h,1.)
    assert a['fit']==b['fit']
    assert b['held']['score']>a['held']['score']
    assert m.improved(a,m.measure(goal,goal,w,h,1.))
    assert not m.improved(a,dict(fit=a['fit'],held=b['held']))


def test_bound_scales_whole_field_when_one_crest_would_be_too_steep():
    cam=camera()
    pts=np.array([[-1.,-39.,110.],[2.,-39.,110.],[2.,-39.9,110.],[-1.,-39.9,110.]])
    q=np.array([[0,1,2,3]])
    u,ray=m.field(pts,cam)
    raw=np.full(u.shape[1],1.)
    s=m.constrain(raw,u,ray,pts,q,cam)
    assert 0.<s[0]<.25
    np.testing.assert_allclose(s,s[0])
    proof=m.check_displacement(pts,q,cam,m.pose(u,ray,s))
    assert proof['slope']<=m.OPT['max_slope']


def test_discrete_search_blind_choice_then_strict_independent_verification():
    base=dict(score=.11,detail=.05,texture=.04,tone=.08,broad=.06)
    a=dict(fit=base,held=base)
    b=dict(fit=dict(base,score=.09),held=dict(base,score=.14))
    c=dict(fit=dict(base,score=.093),held=dict(base,score=.096))
    d=m.assess([a,b,c])
    assert d['index']==1 and not d['accepted']
    assert m.assess([a,c])==dict(index=1,accepted=True)
    assert m.assess([c,a])==dict(index=0,accepted=False)
    with pytest.raises(ValueError):
        m.assess([a])
