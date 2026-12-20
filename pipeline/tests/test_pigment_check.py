import numpy as np


def test_pigment_benchmark_estimates_only_the_scale_from_calibration_pixels():
    from scripts.pigment_benchmark import error
    rng=np.random.default_rng(19)
    target=.1+.33*rng.random((123,121,3))
    clean=target*np.array([1.,.62,1.45])
    tinted=clean.copy()
    tinted[:,60:]*=.53
    a=error(target,clean,np.ones((123,121)))
    b=error(target,tinted,np.ones((123,121)))
    assert a['log_error']<1.e-5 and a['test_pixels']>620
    assert b['log_error']>.23 and b['broad_log_error']>.205


def test_detail_benchmark_excludes_unmeasured_surface_and_eyewear():
    from scripts.pigment_benchmark import error
    rng=np.random.default_rng(124)
    a=rng.uniform(.02,.56,(128,200,3))
    valid=np.ones(a.shape[:2])
    valid[:,62:89]=0
    b=a.copy()
    b[:,62:89]=.91
    scores=error(a,b,valid)
    assert scores['log_error']<1.e-6 and scores['broad_log_error']<1.e-6


def test_corrected_pigment_uses_paired_estimator_and_suppresses_hard_occlusions():
    from scripts.portrait_study import paired
    x,y=np.meshgrid(np.arange(205),np.arange(150))
    bias=.43+.037*np.sin(x/8.)
    src=np.repeat(bias[:,:,None],3,axis=2)
    skin=src.copy()
    src*=np.array([.93,.81,.75])
    mole=(x-137)**2+(y-75)**2<9**2
    skip=abs(x-83)<8
    src[mole]*=.72
    src[skip]*=.3
    offset,scale=paired(src,skin,1.-skip,1.)
    assert np.max(abs(offset[skip]))<.019
    assert offset[mole].mean()<-.122 and np.max(abs(offset[x<35]))<.011
    np.testing.assert_allclose(scale,[.93,.81,.75],atol=.005)
