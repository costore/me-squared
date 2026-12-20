import numpy as np
from scripts import appearance_metrics as m


def test_feature_alignment_preserves_locations_and_constant_background():
    y,x=np.mgrid[:210,:180]
    mask=((x-79)**2/62**2+(y-102)**2/85**2)<1
    face=np.full((*mask.shape,3),.70,'f')
    mask=np.array(mask)
    p=m.frame(mask,.044)
    image,weights=m.aperture(face,mask,dict(skin=mask),p,126,14)
    assert image.shape[0]%14==image.shape[1]%14==0
    assert image.shape[:2]==tuple(x*14 for x in weights['skin'].shape)
    assert weights['skin'].max()>.999
    assert np.max(image)<.71 and np.min(image)>.22
    second=face.copy()
    second[~mask]=.12
    np.testing.assert_allclose(image,m.aperture(second,mask,dict(skin=mask),p,126,14)[0],atol=1.e-6)


def test_cosine_preserves_identity_but_detects_patch_permutation():
    rng=np.random.default_rng(47)
    a=rng.normal(size=(5,4,16)).astype('f')
    assert np.max(abs(m.angular(a,a*2.5)))<.00001
    assert m.angular(a,a[::-1]).mean()>.45


def test_scored_regions_are_weighted_inside_valid_tiles():
    diff=np.array([[.1,.5],[.3,.4]],'f')
    summary=m.aggregate(diff,{'cheek':np.array([[1.,0.],[.5,0.]]),'empty':np.zeros((2,2))})
    assert abs(summary['cheek']-(.1+.3*.5)/1.5)<1.e-5
    assert 'empty' not in summary
