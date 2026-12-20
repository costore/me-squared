import numpy as np
import pytest
from scripts import strand_bundle as b


def setup(seed=106):
    rng=np.random.default_rng(seed)
    xy=(rng.random((43,2))*np.array([33.,30.])+5.)
    axis=np.tile([0.,-.91],(len(xy),1))+rng.normal(scale=.27,size=xy.shape)
    knots=xy[:,None]+np.arange(4)[None,:,None]*axis[:,None,:]
    diameter=rng.uniform(.24,.78,size=knots.shape[:2])
    return rng,knots,diameter


def test_integrated_b_spline_has_no_grid_phase_bias():
    rng,q,d=setup()
    geom=b.quadrature(q,d)
    tau=b.extinction(geom,np.zeros((len(q),2)),(50,52))
    total=np.sum(np.linalg.norm(np.diff(q,axis=1),axis=-1)*.5*(d[:,:-1]+d[:,1:]))
    assert np.isclose(tau.sum(),total,rtol=1.e-6)
    assert tau.min()>=-1.e-9
    moved=b.quadrature(q+.325,d)
    assert np.isclose(b.extinction(moved,np.zeros((len(q),2)),(50,52)).sum(),total,rtol=1.e-6)


def test_physical_tip_gradient_matches_a_finite_difference():
    rng,q,d=setup()
    prior=b.quadrature(q,d)
    x=rng.normal(scale=.1,size=(len(q),2))
    direction=rng.normal(size=x.shape)
    weight=rng.normal(size=(46,48))
    eps=.00001
    def cost(s):
        return np.sum(b.extinction(prior,x+s*direction,weight.shape)*weight)
    reference=(cost(eps)-cost(-eps))/(2.*eps)
    actual=np.sum(direction*b.derivative(prior,x,weight))
    assert np.isclose(actual,reference,atol=1.e-5,rtol=1.e-5)


def test_hair_response_recovers_a_known_control_and_guards_flat_regions():
    y,x=np.mgrid[:130,:223]
    a=.12+1.8*x/223.
    a[:,0:40]=0.
    back=.814+.036*np.sin(y*.04)
    amp=.531+np.zeros_like(back)
    heights=np.array([1.,.06,.65,1.32])
    planes=np.stack([back-amp*(1.-np.exp(-k*a)) for k in heights])
    gain=b.sensitivity(a,planes,heights,1.)
    assert np.allclose(gain[25:93,102:175],.531,atol=.021)
    assert np.all(gain[:,0:18]<.002)
    assert np.isfinite(gain).all()


def test_demands_components_in_front_of_the_camera():
    rng,q,d=setup()
    d[-1,2]=-1.
    with pytest.raises(ValueError):
        b.quadrature(q,d)


def example():
    rng,q,d=setup()
    y,x=np.mgrid[:45,:50]
    weight=np.ones_like(y,dtype='d')
    weight[(x+y//2)%5==1]=0.
    frame=.45+.061*np.sin(.48*y+.39*x)
    photo=frame+.062*rng.normal(size=y.shape)
    geometry=b.quadrature(q,d)
    start=b.extinction(geometry,np.zeros((len(q),2)),y.shape)
    model=dict(coded=geometry,tau=start,amplitude=np.full(y.shape,.5),
               mask=weight,photo=photo,base=frame,px=1.)
    return model,rng,q


def test_no_pixel_leakage_and_adjoint_on_normalized_highpass():
    m,rng,q=example()
    move=rng.normal(scale=.17,size=(len(q),2))
    v=rng.standard_normal(move.shape)
    eps=.00001
    def eval_loss(t):
        return b.objective(m,move+t*v)[0]
    fd=(eval_loss(eps)-eval_loss(-eps))/(2*eps)
    value,gradient=b.objective(m,move)
    assert np.isclose(fd,(v*gradient).sum(),rtol=.0001,atol=.000001)
    m['photo'][m['mask']==0.]=100.
    other,j=b.objective(m,move)
    assert value==pytest.approx(other,abs=1.e-11) and np.allclose(j,gradient)


def test_cast_keeps_root_and_original_depth():
    from scripts.camera import Camera
    cam=Camera(820,925,[.01,.09,-.01,2.3,1.7,520.,984.])
    rng,q,d=setup()
    src=cam.unproject(q,np.full(q.shape[:2],471.))
    tip=rng.normal(size=(len(q),2))
    out=b.cast(cam,src,tip)
    assert np.allclose(out[:,0],src[:,0])
    assert np.allclose(cam.depth(out),cam.depth(src))
    assert np.allclose(cam.project(out)[:,-1]-q[:,-1],tip,atol=.0001)


def test_disallowed_regression_even_if_training_and_holdout_decline():
    a=dict(fit=.5,held=.53,spectrum=.12,tone=.24,direction=.12,overall=.38)
    assert b.qualifies(a,dict(a,fit=.39,held=.49))
    assert not b.qualifies(a,dict(a,fit=.37,held=.44,spectrum=.143))
    assert not b.qualifies(a,dict(a,fit=.36,held=.54))
