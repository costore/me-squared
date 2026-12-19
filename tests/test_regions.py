import importlib.util
import numpy as np


def test_frame_strip_does_not_erase_eye_inside_lens():
    assert importlib.util.find_spec('scripts.regions')
    from scripts.regions import stroke
    path=[[10,5],[15,10],[10,15],[5,10]]
    ring=stroke((22,22),path,2,True)
    assert ring[10,10]==0
    assert ring[10,15]>.98
    assert ring[3,2]==0


def test_color_transfer_roundtrip_and_linear_luminance():
    assert importlib.util.find_spec('scripts.regions')
    from scripts.regions import linear, srgb
    rgb=np.array([0.,.04,.5,1.],np.float32)
    np.testing.assert_allclose(srgb(linear(rgb)),rgb,atol=1.e-6)
    assert abs(linear(rgb)[2]-.214)<.001
