import numpy as np
from scripts.camera import Camera


def test_slide_preserves_all_apparent_centrelines_and_shell_directions():
    from scripts.vertex import slide
    cam=Camera(1200,1600,[.03,.056,-.012,1.,-17.,425.,1830.])
    xyz=np.array([[[7.,36.,121.],[52.,19.,118.]],[[10.,42.,124.],[33.,9.,119.]]])
    fitted=slide(cam,xyz,7.)
    np.testing.assert_allclose(cam.project(fitted),cam.project(xyz),atol=1e-6)
    np.testing.assert_allclose(fitted[:,:,2],xyz[:,:,2]-7.,atol=1.e-5)
    assert np.all(cam.depth(fitted)>cam.depth(xyz))


def test_support_preserves_anchor_and_pad():
    from scripts.vertex import ease_bar
    outline=np.array([[2.,5.,120.],[5.,6.,119.],[6.,7.,119.]])
    raw=np.column_stack([np.linspace(5,6,20),np.linspace(6,5,20),np.linspace(119.,103.,20)])
    changed=ease_bar(raw,outline,outline-[0.,0.,7.])
    np.testing.assert_allclose(changed[0],outline[1]-[0.,0.,7.])
    np.testing.assert_allclose(changed[-1],raw[-1])
    assert (np.diff(changed[:,2])<=0.).all()


def test_choose_lens_plane_respects_vertex_distance_and_clearance():
    from scripts.vertex import select_frame
    options=[dict(depth=0.,gap=[25.,26.],minimum=5.),dict(depth=8.,gap=[16.,17.],minimum=2.5),
             dict(depth=11.,gap=[14.,14.],minimum=.35)]
    best=select_frame(options,14.,1.45)
    assert best['depth']==8.
