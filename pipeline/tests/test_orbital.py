import numpy as np
from scripts import orbital


def grid():
    y,x=np.mgrid[-23:24,-24:25].astype(float)
    v=np.stack([x,y,.03*x+.02*y],axis=2).reshape(-1,3)
    a=np.arange(x.size).reshape(x.shape)
    q=np.column_stack([k[:-1,:-1].ravel() for k in (a,a+1,a+1+x.shape[1],a+x.shape[1])])
    return v,q,x.ravel(),y.ravel()


def test_taper_removes_a_fitting_boundary_while_retaining_underlying_face():
    v,q,x,y=grid()
    line=x+np.cos(.18*y)
    bad=np.exp(-line**2/3.3**2)
    learn=.34+np.tanh(y/5.)*.05
    observation=learn*(1-bad)
    reach=np.clip(np.minimum(18.-abs(x),17.-abs(y))/6.,0.,1.)
    value,stats=orbital.extend(v,q,observation,reach,bad,orbital.OPT)
    mask=(abs(line)<4.)&(abs(y)<10.)
    old=np.mean(abs(observation[mask]-learn[mask]))
    revised=np.mean(abs(value[mask]-learn[mask]))
    assert revised<old*.55 and stats['bending'][1]<stats['bending'][0]
    np.testing.assert_array_equal(value[reach==0],observation[reach==0])


def test_no_drift_for_constant_background_correction():
    v,q,x,y=grid()
    gate=np.clip(np.minimum(15.-abs(x),19.-abs(y)),0.,1.)
    field=np.full(len(v),.43)
    out,stats=orbital.extend(v,q,field,gate,(x==0).astype(float),orbital.OPT)
    np.testing.assert_allclose(out,field,atol=1.e-6)
    assert stats['peak_mm']<1.e-6


def test_view_ray_adjustment_preserves_all_calibrated_pixels():
    from scripts.camera import Camera
    cam=Camera(1280,1707,[.045,.067,-.09,1.2,-7.,420.,1828.])
    v,q,x,y=grid()
    step=.054*np.sin(x*.1)
    moved=orbital.on_rays(v,cam,step)
    np.testing.assert_allclose(cam.project(moved),cam.project(v),atol=1.e-6)
    np.testing.assert_allclose(cam.depth(moved)-cam.depth(v),step,atol=1.e-7)
