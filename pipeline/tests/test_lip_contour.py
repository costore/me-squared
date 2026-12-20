import numpy as np


def test_measures_subpixel_displacement_in_lip_valley():
    from scripts.lip_contour import minimum
    y,x=np.mgrid[:112,:222]
    samplex=np.arange(28,196)
    t=lambda x:52.6+np.sin(x/34.)*4.3
    shade=.37+.14*x/x.max()
    image=shade-.19*np.exp(-.5*((y-t(x)-2.24)/2.18)**2)
    offset,certainty=minimum(image.astype('f'),samplex,t(samplex),1.)
    assert np.percentile(np.abs(offset-2.24),90)<.15
    assert certainty.min()>.67
    _,flat=minimum(shade.astype('f'),samplex,t(samplex),1.)
    assert flat.max()<.003


def test_smooth_strip_does_not_trust_missing_or_clipped_pixels():
    from scripts.lip_contour import interpolate
    t=np.arange(270)
    true=1.3*np.cos(t/30.)
    weight=np.ones_like(true)
    weight[154:166]=0
    target=true.copy()
    target[154:166]=8.
    target[45]+=10
    result=interpolate(target,weight,1.,.84,1.3)
    assert np.max(abs(result-true))<.24


def test_opposed_lip_coordinates_retain_depth_and_close_separation():
    from scripts.lip_contour import adjust
    from scripts.camera import Camera
    c=Camera(1280,1707,[.0,.0,.0,.0,.0,441.,1830.])
    top=np.linspace(490.,769.,135)
    coords=np.r_[np.c_[top,np.full_like(top,1104.)],np.c_[top,np.full_like(top,1104.32)]]
    v=c.unproject(coords,np.full(len(coords),342.)).astype('f')
    data=dict(axis=top,offset=1.7+.33*np.sin(top*.07),seam=np.full_like(top,1104.))
    out,report=adjust(v,c,data,1.,[28.,29.,.44])
    assert np.allclose(c.depth(v),c.depth(out))
    dy=c.project(out)[135:,1]-c.project(out)[:135,1]
    assert np.all(dy>.301) and np.all(dy<.334)
    assert 0.<report['peak_mm']<=.44+1.e-5


def test_rejected_flow_does_not_change_shape():
    from scripts.lip_contour import blend
    measured=np.ones(256)*1.44
    assert np.allclose(blend(measured,measured*(-7),np.ones(256),False),measured)
    assert np.allclose(blend(measured,measured*(-7),np.ones(256),True),measured)
    assert np.all(blend(measured,measured*.75,np.ones(256),True)<measured)
