import numpy as np
import pytest
from scripts import relay


def synthetic():
    rng=np.random.default_rng(35)
    n=103
    d=rng.normal(0.,.036,(n,3))+[.23,-.91,.047]
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    p=rng.normal(0.,.003,(n,3))+[.035,-.109,.032]
    v=np.arange(n)
    u=np.zeros(n)
    ones=u+1.
    return np.column_stack([ones,u,v,u,p,d,ones])


def test_pair_by_eye_interface_pixel_preserves_order_and_visibility():
    a=synthetic()
    b=a[::2][::-1].copy()
    b[2,1]=1.
    orig,final=relay.paired(a,b)
    assert len(orig)==len(b)-1
    assert np.array_equal(orig,final)
    with pytest.raises(ValueError):
        relay.paired(a,np.vstack([b,b[:1]]))


def test_measured_displacement_of_lens_lights_is_a_rigid_motion():
    a=synthetic()
    b=a.copy()
    angle=np.deg2rad(4.3)
    c,s=np.cos(angle),np.sin(angle)
    rot=np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
    shift=np.array([.0,-.002,.0004])
    b[:,4:7]=a[:,4:7]@rot.T+shift
    b[:,7:10]=a[:,7:10]@rot.T
    b[14,7:10]*=-1.
    res=relay.transport(a,b,dict(eye=1,kind=0,location=[.249,-.952,.06],radius=.098))
    m=np.asarray(res['matrix'])
    np.testing.assert_allclose(m[:3,:3],rot,atol=2.e-5)
    np.testing.assert_allclose(m[:3,3],shift,atol=.0001)
    assert np.linalg.det(m[:3,:3])==pytest.approx(1.)
    assert res['count']>12 and res['after']<.001
    m0=relay.fraction(m,0.)
    np.testing.assert_allclose(m0,np.eye(4),atol=1.e-8)
    m1=relay.fraction(m,1.)
    np.testing.assert_allclose(m,m1,atol=1.e-8)
    m2=relay.fraction(m,.72)
    np.testing.assert_allclose(m2[:3,:3].T@m2[:3,:3],np.eye(3),atol=1.e-8)


def test_no_reassignment_or_fabricated_reflection_on_a_missing_interface():
    a=synthetic()
    res=relay.transport(a,a,dict(eye=0,kind=1,location=[-.21,-.917,.012],radius=.062))
    np.testing.assert_array_equal(res['matrix'],np.eye(4))
    assert not res['count']
    with pytest.raises(ValueError):
        relay.fraction(np.diag([1.,2.,1.,1.]),1.1)


def test_environment_turn_inverts_camera_reflection_not_the_source_rig():
    from scipy.spatial.transform import Rotation
    base=[.17,.0,.91]
    a=Rotation.from_euler('xyz',[.082,.002,-.002])
    trial=relay.mapping(base,[a.as_matrix()]*4,1.)
    d=np.array([-.11,-.84,.061])
    assert np.allclose(Rotation.from_euler('xyz',trial).apply(a.apply(d)),Rotation.from_euler('xyz',base).apply(d))
    assert np.allclose(relay.mapping(base,[a.as_matrix()],0.),base)
    with pytest.raises(ValueError):
        relay.mapping(base,[a.as_matrix()],-1.1)


def test_joint_objective_is_train_only_with_eye_and_skin_constraints():
    ref=dict(error=22.,edge=12.,shadow=18.,streak=44.,wider=4.)
    nose={k:v*.85 for k,v in ref.items()}
    base=dict(band=ref,left=.083,right=.084,colour=.04,eyes=6.6,details=.009)
    good=dict(base,band=nose,left=.081,right=.082,eyes=6.57)
    bad=dict(good,right=.097,eyes=7.1)
    r=[dict(fit=base,held=base),dict(fit=bad,held=good),dict(fit=good,held=bad)]
    assert relay.select(r)==2
    assert not relay.stable(r[0],r[2])
    r[2]['held']=good
    assert relay.stable(r[0],r[2])
