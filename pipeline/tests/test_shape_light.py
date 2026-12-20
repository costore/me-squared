import numpy as np
from scripts.camera import Camera


def grid(n):
    x,y=np.meshgrid(np.linspace(-22.,22.,n),np.linspace(-30.,30.,n))
    idx=np.arange(x.size).reshape(x.shape)
    faces=np.stack([idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1]],2).reshape(-1,4)
    p=np.stack([x,y,x*0.0],2).reshape(-1,3)
    return p,faces,Camera(620,850,[0.,0.,0.,.6,1.,252.,807.])


def test_quad_shading_jacobian_matches_finite_difference_along_perspective_rays():
    from scripts.shape_light import light_jacobian
    v,q,camera=grid(8)
    v[:,2]=np.sin(v[:,0]*.35)+np.cos(v[:,1]*.22)
    lights=np.array([[.13,.81,.47],[-.42,.23,.51]])
    flux=np.array([1.,.58])
    def predict(p):
        return light_jacobian(p,q,camera,lights,flux,.13,np.array([.21,.17]))
    log_y,jacobian=predict(v)
    direction=np.random.RandomState(45).normal(size=len(v))
    shifted=camera.unproject(camera.project(v),camera.depth(v)+direction*.00001)
    actual=(predict(shifted)[0]-log_y)/.00001
    np.testing.assert_allclose(jacobian@direction,actual,atol=1e-5)


def test_shape_from_radiance_preserves_locked_edges_and_reduces_error():
    from scripts.shape_light import light_jacobian,solve
    v,q,cam=grid(36)
    def predict(p):
        return light_jacobian(p,q,cam,np.array([[.025,.81,.47]]),np.ones(1),.14,np.array([.22]))
    x,y=v[:,:2].T
    good=(abs(x)<20)&(abs(y)<25)
    delta=1.6*np.exp(-((x+4)/8.)**2-((y-.5)/8.)**2)
    ideal=cam.unproject(cam.project(v),cam.depth(v)+delta)
    initial,jac=predict(v)
    expected=predict(ideal)[0]
    cfg=dict(stiffness=.06,smoothing=.075,rigidity=.086,max_mm=2.,gain=1.)
    new,report=solve(v,q,cam,good.astype(float),expected-initial,jac,cfg)
    actual=predict(new)[0]
    assert np.linalg.norm(actual-expected)<np.linalg.norm(initial-expected)*.5
    assert np.max(np.linalg.norm(new[~good]-v[~good],axis=-1))<1.e-5
    np.testing.assert_allclose(cam.project(new),cam.project(v),atol=1.e-5)
    assert report['fitted_rms_log_intensity']<report['initial_rms_log_intensity']


def test_curvature_pass_damps_alternating_crease_without_shrinking_a_plane():
    from scripts.tissue_shape import polish_local
    x,y=np.meshgrid(np.arange(20),np.arange(24))
    p=np.stack([x.ravel()**1.17,y.ravel(),.12*x.ravel()**1.17-.15*y.ravel()],1).astype(float)
    w=np.zeros(x.shape)
    w[3:-4,3:-4]=1.
    si=np.arange(len(p)).reshape(x.shape)
    q=np.stack([si[:-1,:-1],si[:-1,1:],si[1:,1:],si[1:,:-1]],-1).reshape(-1,4)
    clean=polish_local(p,q,w.ravel(),6,.55)
    assert np.max(np.abs(p-clean))<1.e-5
    p[:,2]+=.17*(2*(x.ravel()%2)-1)
    out=polish_local(p,q,w.ravel(),5,.53)
    band=(w>0.).ravel()
    assert np.std((out[:,2]-.12*out[:,0]+.15*out[:,1])[band])<.045
    assert np.array_equal(out[~band],p[~band])
