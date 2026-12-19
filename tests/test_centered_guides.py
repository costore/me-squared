import numpy as np
from scripts.centered_guides import register,centered_geometry,select
from scripts.strand_inverse import splat
from scripts.camera import Camera


def test_measure_registration_consistent_with_rasterized_impulses_in_fractional_pixels():
    rng=np.random.default_rng(484)
    p=rng.uniform(4.,74.,(74,15,2))
    w=rng.uniform(.2,1.1,p.shape[:2])
    seen=splat(p+[-.468,-.551],w,80,80)
    mask=np.ones((80,80),'f')
    offset,f=register(p,w,seen,mask,1.)
    assert f['fitted']['check']>.993
    assert f['initial']['check']<.891
    np.testing.assert_allclose(offset,[-.468,-.551],atol=.024)


def test_projection_does_not_change_world_pose_and_preserves_pixel_depth():
    camera=Camera(320,240,np.array([.25,.02,.01,-.57,1.6,350.,675.]))
    x=np.array([[4.,-5.,22.],[9.,11.,23.]])
    offset=np.array([-.51,-.46])
    change=centered_geometry(camera,offset)
    np.testing.assert_allclose(change.project(x)-camera.project(x),np.tile(offset,(2,1)))
    np.testing.assert_allclose(change.unproject(change.project(x),change.depth(x)),x,atol=1.e-7)
    np.testing.assert_equal(camera.center,[160.,120.])


def test_folded_hair_or_individual_pixel_harm_do_not_win_by_contrast():
    records=[dict(index=0,safe=True,train=dict(loss=.42,luma_mae=.078)),
          dict(index=1,safe=True,train=dict(loss=.34,luma_mae=.092)),
          dict(index=2,safe=True,train=dict(loss=.36,luma_mae=.077)),
          dict(index=3,safe=False,train=dict(loss=.22,luma_mae=.056))]
    assert select(records)==2
