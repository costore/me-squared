import numpy as np
import pytest
from scripts import shaft_flow as flow


def test_image_structure_measures_unsigned_strand_direction_and_rejects_held_pixels():
    y,x=np.mgrid[:109,:121]
    valid=np.ones_like(x,'f')
    valid[29:80,40:51]=0.
    raw=np.float32(.57+.19*np.sin((x*.8+y*.6)*1.7))
    raw0=flow.lines(raw,valid,1.)
    mask=valid>.9
    np.testing.assert_allclose(np.median(raw0[mask],axis=0)[:2],[-.28,-.96],atol=.045)
    raw[valid==0.]=.0
    np.testing.assert_allclose(flow.lines(raw,valid,1.),raw0)
    assert np.max(abs(flow.lines(np.zeros_like(raw),valid,1.)))==0.


def test_motion_half_angle_respects_wrap_and_confidence():
    x=np.array([.12,1.55,.35,-.8])
    y=np.array([.26,-1.54,1.21,-.51])
    def line(u):
        return np.stack([np.cos(2*u),np.sin(2*u),np.ones_like(u)],1)
    a,b=line(x),line(y)
    a[3,:]=0
    angle=flow.rotation(a,b,limit=.26)
    np.testing.assert_allclose(angle,[.14,np.pi-3.09,.26,.0],atol=.002)


def test_projected_response_preserves_each_root_and_unobserved_geometry():
    p=np.zeros((4,5,3),'f')
    p[:,:,0]=np.linspace(.0,2.,5)
    p[:,2,1]=.1
    p[:,:,2]=4
    r=np.full(p.shape[:2],.043,'f')
    active=np.float32([1.,0.,.65,.0])
    ray=np.tile([0.,0.,1.],(4,1))
    m=np.array([.17]*4)
    q,rad=flow.motion(p,r,ray,active,m,[1.,.43,.72])
    np.testing.assert_array_equal(q[:,0],p[:,0])
    np.testing.assert_array_equal(q[active==0],p[active==0])
    np.testing.assert_array_equal(rad[active==0],r[active==0])
    np.testing.assert_allclose(np.linalg.norm(q[:,-1]-q[:,0],axis=1),2.,atol=1.e-5)
    assert np.all(rad>0) and q[0,-1,1]<-.31
    with pytest.raises(ValueError):
        flow.motion(p,r,ray,active,m,[2.,-1.,3.])


def test_coarse_tone_alone_cannot_pass_a_directional_groom_check():
    a={'fit':1.,'held':1.,'orientation':1.,'texture':1.,'coverage':1.}
    b=dict(a,fit=.97,held=.95,orientation=.85)
    assert flow.qualified(a,b)
    assert not flow.qualified(a,dict(b,orientation=1.04))
    assert not flow.qualified(a,dict(b,texture=1.12))
    assert not flow.qualified(a,dict(b,held=1.02))


def test_calibrated_indices_apply_only_to_declared_roots():
    p=np.zeros((32,5,3),'f')
    r=np.full((32,5),.033,'f')
    ids=np.int32([5,9,13])
    data={'ids':ids,'points':np.stack([p[ids],p[ids]+.31]),'radii':np.stack([r[ids],r[ids]*.63])}
    q,u=flow.variant(p,r,data,1)
    np.testing.assert_allclose(q[ids],.31)
    np.testing.assert_allclose(u[ids],.033*.63)
    assert not q[:4].any() and not p.any()
    with pytest.raises(ValueError):
        flow.variant(p,r,{**data,'ids':np.int32([2,6,6])},1)
    with pytest.raises(ValueError):
        flow.variant(p,r,data,2)


def test_orientation_measurement_compares_order_and_fade_within_holdout():
    y,x=np.mgrid[:118,:219]
    w=np.ones_like(x,'f')
    photo=np.float32(.54+.26*np.cos(.59*x+1.3*y))
    wrong=np.float32(.54+.26*np.cos(.59*y-1.3*x))
    held=(x//15+y//15)%5==0
    before=flow.score(photo,wrong,w,held,1.)
    after=flow.score(photo,photo,w,held,1.)
    assert after['orientation']<.02*before['orientation']
    assert after['held']<.001
    wrong[held]=.92
    assert flow.score(photo,wrong,w,held,1.)['fit']==pytest.approx(before['fit'],abs=1.e-7)
