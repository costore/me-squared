import numpy as np
import pytest
from scripts import strand_balance as s
from scripts.strand_bundle import quadrature,extinction


def data():
    p=np.array([[[4.2,5.3],[6.1,4.9],[8.6,1.8]],[[3.1,4.2],[5.8,5.1],[7.1,7.2]]])
    d=np.array([[.4,.3,.07],[.65,.39,.07]])
    coded=quadrature(p,d)
    return coded,(11,13)


def test_curve_raster_keeps_opacity_and_weighted_tone_separate():
    g,shape=data()
    v=np.array([[.23,.04,1.18,.087],[-.1,.12,1.18,.21]])
    tau,eta=s.integrate(g,v,shape)
    assert np.max(abs(tau-extinction(g,v[:,:2],shape)*1.18))<1.e-10
    assert np.isclose(np.sum(tau),np.sum(g[1][:,2])*1.18)
    expected=np.sum(g[1][:,2]*v[g[0],3]*1.18)
    assert np.isclose(eta.sum(),expected)


def test_overlapping_fibres_have_analytic_tone_width_and_motion_gradient():
    g,shape=data()
    r=np.random.default_rng(147)
    model=dict(coded=g,base=r.random(shape),photo=r.random(shape),weight=r.random(shape),
               absorption=r.random(shape),reflectance=r.random(shape),px=.82,
               tau=extinction(g,np.zeros((2,2)),shape))
    x=np.array([[.33,.04,1.18,-.047],[-.1,.12,.85,.081]])
    value,jac=s.objective(model,x)
    assert np.isfinite(value) and jac.shape==x.shape
    for d in np.eye(x.size).reshape(x.size,*x.shape):
        h=2.e-6
        v=(s.objective(model,x+h*d)[0]-s.objective(model,x-h*d)[0])/(2*h)
        assert (d*jac).sum()==pytest.approx(v,rel=2.e-5,abs=2.e-7)


def test_extinction_limit_near_zero_and_saturation():
    t=np.array([0.,1.e-10,.05,1.,36.])
    f,df=s.mean_opacity(t)
    assert f[0]==pytest.approx(1.) and df[1]==pytest.approx(-.5)
    assert np.all(df<0) and np.all(f>0)
    np.testing.assert_allclose(f*t,1.-np.exp(-t),atol=1.e-11)


def test_independent_light_return_calibration():
    tau=np.ones((20,32))*.63
    levels=np.array([[1.,0.],[.13,0.],[.61,0.],[1.,.21],[1.19,.08]])
    frames=np.stack([.45+.36*(np.exp(-tau*r)-np.exp(-tau))+.62*t*(1.-np.exp(-tau*r)) for r,t in levels])
    a,b=s.calibrate(tau,frames[:-1],levels[:-1],1.)
    assert abs(a.mean()-.36)<.016 and abs(b.mean()-.62)<.044
    predictions=s.prediction(tau,a,b,levels[-1])
    assert np.mean(abs(predictions-frames[-1]+frames[0]))<.003


def test_scale_anchored_at_root_and_pigment_stays_physical():
    from scripts.camera import Camera
    g,shape=data()
    x=np.array([[.22,-.11,1.11,-.015],[-.18,.3,.71,.12]])
    p=np.array([[[1.,4.,56.],[1.,4.5,56.3],[1.4,5.,56.6]],[[2.,3.,61.],[3.,4.,61.6],[3.,4.5,62.]]])
    class View:
        def project(self,p): return p[...,:2]
        def depth(self,p): return p[...,2]
        def unproject(self,xy,d): return np.concatenate((xy,d[...,None]),axis=-1)
    r=np.full(p.shape[:2],.035)
    c=np.array([.02,0.])
    q,w,k=s.apply(p,r,c,np.array([0,1]),x,.76,View())
    np.testing.assert_array_equal(p[:,0],q[:,0])
    assert np.min(w)>0 and np.min(k)>=0 and np.max(k)<=1.
    assert np.allclose(q[:,-1,:2]-p[:,-1,:2],.76*x[:,:2])
    with pytest.raises(ValueError):
        s.apply(p,r,c,np.array([0,1]),3.*x,1.,View())


def test_solver_preserves_bounds_and_improves_the_training_image():
    coded,shape=data()
    tau=extinction(coded,np.zeros((2,2)),shape)
    base=.25+.4*np.exp(-tau)
    photo=.25+.4*np.exp(-tau*1.39)
    model=dict(coded=coded,tau=tau,base=base,photo=photo,weight=np.ones_like(base),px=1.,
               absorption=np.full_like(tau,.4),reflectance=np.full_like(tau,.52))
    basis=np.tile(np.eye(2)[None],(2,1,1))
    state,rec=s.recover(model,basis,np.array([.55,.57]),np.array([1.4,1.48]),np.array([0.,.03]))
    assert rec['final']<rec['initial']
    assert np.all(state[:,2]>1.) and np.all(state[:,2]<1.5)
    assert state[0,3]>=0. and state[1,3]>=-.03000001


def test_sensor_displacement_envelope_decreases_near_boundary():
    p=np.array([[[1.,1.,50.],[2.,2.,50.]],[[1.,1.,49.],[2.,2.,49.]]])
    class Cam:
        def project(self,q): return q[...,:2]
        def depth(self,q): return np.full(q.shape[:-1],250.)
        f=1000.
    params=s.extent(Cam(),p,np.array([1.,.25]),'beard')
    assert params.shape==(2,2,2)
    assert np.linalg.norm(params[1])<np.linalg.norm(params[0])
    assert np.allclose(np.sum(params[:,0]*params[:,1],1),0.)
    assert np.linalg.norm(params[0,0])<=4.*s.OPT['beard']['span_mm']
