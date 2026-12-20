import numpy as np
import importlib.util


def test_nearer_surface_occludes_and_barycentric_interpolation():
    assert importlib.util.find_spec('scripts.raster')
    from scripts.raster import rasterize, interpolate
    xy = np.array([[0.,0.],[4.,0.],[0.,4.],[0.,0.],[4.,0.],[0.,4.]])
    faces = np.arange(6).reshape(2,3)
    depth, which, bary = rasterize(xy,faces,np.array([20.,20.,20.,5.,5.,5.]),5,5)
    assert which[1,1] == 1
    assert which[4,4] == -1
    assert depth[1,1] == 5
    np.testing.assert_allclose(bary[1,1],[.5,.25,.25])
    v = interpolate(np.c_[xy, np.arange(6)],faces,which,bary)
    np.testing.assert_allclose(v[1,1], [1.,1.,3.75])
    np.testing.assert_allclose(v[4,4], [0,0,0])


def test_float_sampling_boundary():
    assert importlib.util.find_spec('scripts.raster')
    from scripts.raster import sample
    img = np.array([[20., 40.],[60.,80.]], np.float32)
    result = sample(img,np.array([[.5,0.],[.5,.5],[1.,1.],[3.,-1.]]))
    np.testing.assert_allclose(result,[30.,50.,80.,40.])
