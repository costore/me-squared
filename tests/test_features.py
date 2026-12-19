import pytest
import importlib.util
import numpy as np


def features():
    assert importlib.util.find_spec('scripts.features')
    from scripts import features as f
    return f


def test_axis_reprojects_to_observed_pupil():
    f=features()
    from scripts.camera import Camera
    cam=Camera(1200,1600,[-.065,.021,.05,15,-25,450,1600])
    c=np.array([32.,37.,80.])
    obs=np.array([825.,763.])
    axis=f.eye_axis(cam,c,15.,obs)
    np.testing.assert_allclose(np.linalg.norm(axis),1.,atol=1.e-5)
    assert np.dot(axis,cam.origin-c)>15.  # camera-facing intersection
    np.testing.assert_allclose(cam.project(c+axis*15.),obs,atol=.025)


def test_tongue_is_a_uv_chart_not_whole_mouth():
    f=features()
    from scripts.face_model import load
    m=load()
    tongue=f.tongue_faces(m)
    ids=np.unique(m.faces[tongue])
    assert 280<len(tongue)<700
    assert ids.min()>16000
    assert np.max(np.abs(m.v[ids,0]))<22
    assert np.max(m.v[ids,1])<-20


def test_frame_follows_view_and_does_not_flatten_depth():
    f=features()
    from scripts.camera import Camera
    cam=Camera(1280,1707,[-.01,-.02,-.026,7,-20,430,1850])
    points=np.array([[338,743],[441,700],[533,692],[614,750]],float)
    obj=f.lens_surface(points,cam)
    np.testing.assert_allclose(cam.project(obj),points,atol=.005)
    assert np.ptp(obj[:,2])>1


@pytest.mark.portrait_data
def test_nose_arms_touch_rims_and_temples_do_not_bow_out():
    f=features()
    from scripts.common import CP
    from scripts.analyze_photos import selected
    from scripts.reconstruct_face import restore
    view=selected()[0]
    if 'frames' not in view['ann']:
        import pytest
        pytest.skip('No frame annotations')
    cam=restore(CP/'03_relief')[0].cameras[0]
    d=f.frame_fit(view['ann'],cam)
    for sign,arm,frame,stem,hinge in zip((-1,1),d['temples'],d['rims'],d['supports'],d['hinges']):
        extension=sign*(cam.project(arm)[:,0]-cam.project(hinge[-1])[0])
        assert extension.max()<6.
        assert np.min(np.linalg.norm(frame[:,None]-stem[None,:],axis=2))<.35
