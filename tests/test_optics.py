import pytest
import numpy as np


def test_dark_rim_fit_respects_local_image():
    from scripts.optical_fit import refine_outline
    # A traced circle is 3 pixels outside the dark support.
    y,x=np.ogrid[:180,:180]
    screen=170.-147.*np.exp(-((np.hypot(y-90,x-90)-63)/2.)**2)
    t=np.arange(80)*np.pi/40.
    guess=90+np.c_[np.cos(t),np.sin(t)]*66.
    points,diameter=refine_outline(screen.astype('f'),guess,1.,160)
    assert abs(np.median(np.linalg.norm(points-90,axis=1))-63)<.5
    assert np.max(abs(np.linalg.norm(points-90,axis=1)-63))<.8
    assert 2.7<np.median(diameter)<5.8


@pytest.mark.portrait_data
def test_earpieces_return_to_skull_and_avoid_severe_intersection():
    from scripts.optical_fit import corrected_frames
    from scripts.generate_textures import load_level
    from scripts.reconstruct_face import restore
    from scripts.analyze_photos import selected
    from scripts.common import CP
    import pytest
    view=selected()[0]
    if 'frames' not in view['ann']:
        pytest.skip('Photo has no frame observations')
    v,n,q,_=load_level(0,1)
    v+=np.load(CP/'feedback/p01_contact/delta.npy')
    cam=restore(CP/'03_relief')[0].cameras[0]
    data,score=corrected_frames(view,cam,v,q)
    for k,arm in enumerate(data['temples']):
        assert np.max(np.linalg.norm(np.diff(arm,axis=0),axis=1))<2.2
        assert score['arms'][k]['tip_clearance_mm']<3.4
        assert score['arms'][k]['min_clearance_mm']>.40
        assert abs(arm[-1,0])<abs(arm[-30,0])
