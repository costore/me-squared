import pytest
from scripts.common import CP
import numpy as np

@pytest.mark.portrait_data
def test_refined_nasal_margins_remain_smooth_and_improve_observed_contour():
    from scripts.correct_surface import alar_profile
    from scripts.generate_textures import load_level
    from scripts.analyze_photos import selected
    from scripts.reconstruct_face import restore
    from scripts.bake import check_normals
    v,n,q,_=load_level(0,1)
    v+=np.load(CP/'feedback/p01_contact/delta.npy')
    view=selected()[0]
    if 'alar' not in view['ann']:
        import pytest
        pytest.skip('No nasal margin annotation.')
    cam=restore(CP/'03_relief')[0].cameras[0]
    out,stats=alar_profile(v,q,cam,view)
    assert stats['after_px']<stats['before_px']-.3
    assert not check_normals(v,out,q)
    assert np.linalg.norm(out-v,axis=1).max()<=1.8


def test_nostril_dark_area_moments_are_image_dependent():
    from scripts.anatomy import aperture
    yy,xx=np.mgrid[:100,:130]
    im=(124.-115.*np.exp(-((xx-66.)/12.)**2-((yy-52.)/5.)**2)).astype('f')
    center,scale=aperture(im,(62,50),.89)
    np.testing.assert_allclose(center,[66.,52.],atol=.9)
    assert 1.9<scale[0]/scale[1]<2.7
