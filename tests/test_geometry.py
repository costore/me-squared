import importlib.util
import numpy as np
import pytest


def module(name):
    import importlib
    assert importlib.util.find_spec('scripts.'+name)
    return importlib.import_module('scripts.'+name)


def test_real_ict_topology_seams_and_pca():
    model = module('face_model').load()
    assert model.v.shape == (26719, 3)
    assert model.modes.shape == (100,26719,3)
    assert np.all(np.std(model.modes[:,:6000],axis=(1,2))>.005)
    assert 125 < model.v[4857,2] < 135
    assert len(model.faces) == 26384
    assert len(model.land) == 68
    assert model.faces.min() >= 0 and model.faces.max() < len(model.v)
    assert model.uv.shape == (26384,4,2)
    assert model.uv[10000,:,0].mean() > 1
    assert model.uv[100,:,0].mean() < 1
    assert len(model.triangles(0,1)) == 2
    assert np.allclose(model.reconstruct(np.zeros(100)),model.v)
    assert np.max(np.abs(model.expr['eyeBlink_R'][:6600,1])) > 3


def test_pose_projection_and_inverse_ray():
    camera = module('camera').Camera(640,480,[0,0,0,10,5,500,800])
    pts = np.array([[0,0,100],[-10,5,0],[0,-5,0]])
    np.testing.assert_allclose(camera.project(pts), [[340,230],[320,224],[336,240]])
    np.testing.assert_allclose(camera.unproject(camera.project(pts),[400,500,500]),pts)
    camera = module('camera').Camera(1080,1440,[.1,.25,.05,0,-2,370,1220])
    np.testing.assert_allclose(camera.unproject(camera.project(pts),camera.depth(pts)),pts,atol=1e-8)


def test_focal_pose_estimation_uses_perspective():
    C = module('camera').Camera
    rng = np.random.default_rng(847)
    v = rng.uniform([-40,-90,0],[70,75,125],size=(100,3))
    camera = C(1200,1600,[.14,.32,-.03,5,-15,516,1790])
    xy = camera.project(v)
    c = module('camera').pose_from_points(v, xy, 1200, 1600, 1320)
    assert np.linalg.norm(c.project(v)-xy,axis=1).mean()<1.
    assert abs(c.f-1790)<35


def test_joint_fit_two_views_one_identity():
    fm = module('face_model').load()
    C = module('camera').Camera
    fitter = module('reconstruct_face')
    a = np.array([.85,-.75,.6,.4,-.5])
    data = []
    for r,blink in [(.01,.25), (.64,.06)]:
        c = C(900,1200,[.06,r,-.005,-80*r,-25,475,1480])
        v = fm.v+np.einsum("i,ijk->jk",a,fm.modes[:5])+fm.expr['eyeBlink_L']*blink
        ids = np.r_[fm.land,np.arange(0,6000,100)]
        xy = c.project(v[ids])
        data.append(fitter.FitView(c, ids, xy, np.ones_like(xy),np.array([blink])))
    fit = fitter.solve(fm,data,5,['eyeBlink_L'],prior=.1)
    assert np.linalg.norm(fit.identity-a)<.06
    assert all(np.abs(np.ravel(fit.expressions)-[.25,.06])<.04)
    assert len(fit.cameras)==2


def test_deformation_without_anchors_preserves_geometry():
    m = module('face_model').load()
    smooth = module('optimize_geometry')
    result = smooth.regularize(m.v,m.faces,np.array([5,985]),np.zeros((2,3)),np.ones(2))
    np.testing.assert_allclose(result,m.v,atol=1e-6)


def test_regularizer_respects_local_anchor_without_moving_the_back():
    m=module('face_model').load()
    smooth=module('optimize_geometry')
    result = smooth.regularize(m.v,m.faces,np.array([4857,966]),np.array([[0.,0.,2.],[0.,0.,0.]]),np.ones(2))
    assert 1.6 < (result-m.v)[4857,2] < 2.01
    assert 1.2 < (result-m.v)[4553,2] < 2.01
    assert abs((result-m.v)[966,2]) < .05
    assert abs((result-m.v)[m.v[:,2].argmin(),2]) < .01


def test_signed_height_from_shading():
    geom=module('optimize_geometry')
    pixel=np.arange(128)
    h=np.broadcast_to(.16*np.sin(2*np.pi*pixel[:,None]/32),(128,128))
    signal=.16*2*np.pi/32*np.cos(2*np.pi*pixel[:,None]/32)*np.ones((1,128))
    result = geom.height_from_shading(signal,0.,1.)
    assert np.corrcoef(result.ravel(),h.ravel())[0,1]>.995
    assert .11 < result.max() < .18
