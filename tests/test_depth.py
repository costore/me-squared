import numpy as np

def test_robust_affine_inverse_depth_ignores_outlying_spectacles():
    from scripts.depth_prior import align
    shape=(110,120)
    d=np.linspace(290.,380.,np.prod(shape)).reshape(shape)
    inverse=.25+3185./d
    inverse[45:49]=20.
    depth,diagnostic=align(inverse,d,np.ones_like(d))
    assert np.max(abs(depth[:42]-d[:42]))<.4
    assert diagnostic['slope']>0
    assert diagnostic['inlier_fraction']>.8

def test_geometric_update_is_robust_bounded_and_exact_on_rays():
    from scripts.depth_prior import relocate
    from scripts.camera import Camera
    c=Camera(120,110,[.05,0.,0.,0,0,407,500])
    vertices=np.array([[0.,0.,100.],[-8.,0.,100.],[8.,0.,102.],[0.,11.,120.]])
    residual=np.full((110,120),19.,dtype='f')
    update=relocate(c,vertices,residual,1.65)
    assert max(np.linalg.norm(update,axis=1))<1.7
    assert np.all(update[:,2]<-.4)
    np.testing.assert_allclose(c.project(vertices),c.project(vertices+update),atol=1e-6)
