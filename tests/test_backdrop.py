import numpy as np


def test_bernstein_grid_sums_to_one_and_has_correct_corners():
    from scripts.backdrop import bases
    corners=bases(np.array([0.,1.,0.,1.]),np.array([0.,0.,1.,1.]))
    assert np.allclose(corners,np.eye(6)[[0,1,4,5]])
    t=np.linspace(0,1,57)
    matrix=bases(t,t[::-1])
    assert np.allclose(matrix.sum(1),1.) and matrix.min()>=0.


def test_smooth_backdrop_ignores_small_non_wall_objects():
    from scripts.backdrop import bases,estimate
    rng=np.random.default_rng(193)
    x,y=rng.random((2,12000))
    design=bases(x,y)
    known=rng.uniform(.2,.49,(6,3))
    scene=design@known
    scene[rng.random(len(x))<.048]=.038
    fit=estimate(design,scene,.0001,.011)
    assert np.max(abs(fit-known))<.016
