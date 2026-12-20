import numpy as np

def test_regional_repair_does_not_preserve_the_obscuring_frame():
    from scripts.intrinsic import diffuse_fill
    y,x=np.ogrid[:200,:310]
    base=np.broadcast_to((x-130.)*.002,(200,310)).astype('f')
    ring=abs(np.hypot(x-140,y-110)-62)<10.
    broken=base.copy()
    broken[ring]=-1.
    result=diffuse_fill(broken,(~ring).astype('f'),[4,16,35])
    assert np.max(abs(result[ring]-base[ring]))<.048
    np.testing.assert_allclose(result[~ring],base[~ring],atol=1.e-6)


def test_zero_support_does_not_fabricate_extreme_pigment():
    from scripts.intrinsic import diffuse_fill
    a=np.ones((45,76,3),'f')
    out=diffuse_fill(a,np.zeros(a.shape[:2],'f'),[6,12])
    assert np.isfinite(out).all() and np.amax(abs(out))==0


def test_eyes_mouth_and_neck_inferred_without_false_photo_evidence():
    from scripts.intrinsic import surface_support
    points=np.array([[0.,30.,108.],[50.,-74.,14.],[87.,30.,-2.],[0.,-110.,40.],[0.,-65.,104.]])
    w=surface_support(points)
    assert w[0]>.98 and w[1]<.05 and w[2]==0 and w[3]==0 and w[4]>.95


def test_occlusion_band_excludes_behind_nose_without_erasing_nose_tip():
    from scripts.intrinsic import occlusion_border
    p=np.array([[20.,1.,103.],[20.,1.,104.8],[0.,1.,125.],[50.,15.,91.],[8.,5.,114.]])
    keep=occlusion_border(p)
    assert min(keep[:2])>.93
    np.testing.assert_allclose(keep[2:],0.)


def test_periodic_hole_interpolation_keeps_gently_changing_color():
    from scripts.intrinsic import harmonic_fill
    y,x=np.mgrid[:280,:310].astype('f')
    base=(.001*x-.0009*y)
    ring=abs(np.hypot(x-140,y-140)-66)<26.
    broken=base.copy()
    broken[ring]=-.68
    result=harmonic_fill(broken,(~ring).astype('f'))
    assert np.max(abs(result[ring]-base[ring]))<.024
    np.testing.assert_allclose(result[~ring],base[~ring],atol=1.e-6)
