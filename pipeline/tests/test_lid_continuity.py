import numpy as np
import pytest
from scripts import lid_continuity as lc


def test_all_bilinear_samples_along_two_uv_copies_keep_the_previous_material():
    n=97
    y,x=np.mgrid[:n,:n]
    pos=np.stack([x.ravel(),y.ravel()],1)
    pair=np.array([[[[4.73,8.01],[53.72,27.13]],[[20.3,58.7],[43.1,81.8]]]])
    weight=lc.keep(pos,pair)
    assert (weight>=0).all() and (weight<=1).all()
    image=weight.reshape(y.shape)
    for a,b in pair[0]:
        points=np.linspace(a,b,300)
        lx,ly=np.floor(points).astype('i').T
        for s in (0,1):
            for t in (0,1):
                assert (image[ly+t,lx+s]==0.).all()
    assert image[91,3]==1 and (np.diff(image,axis=0)**2).max()<.21
    assert np.all(lc.keep(pos,pair[:0])==1.)


def test_full_coverage_is_checked_even_on_corner_only_splits():
    q=np.int32([[0,1,2,3],[0,4,5,6]])
    uv=np.asarray([[[.1,.23],[.18,.22],[.17,.08],[.1,.04]],
                    [[.52,.73],[.63,.7],[.67,.95],[.5,.91]]])
    sites=lc.divisions(q,uv,(100,100))
    anchors=sites.reshape(-1,2)
    for point in [[9.5,76.5],[51.5,26.5]]:
        assert np.min(np.linalg.norm(anchors-point,axis=1))<1.e-4
    assert lc.divisions(q[:1],uv[:1],(100,100)).size==0


def test_reduced_footprint_must_still_support_spatial_lid_response():
    with pytest.raises(ValueError):
        lc.keep(np.ones((2,2)),np.ones((1,3,2)))
    assert lc.valid(dict(max_abs_rgb_255=7.,mean_abs_rgb_255=.37),
                    dict(max_abs_rgb_255=6.98,mean_abs_rgb_255=.37))
    assert not lc.valid(dict(max_abs_rgb_255=7.,mean_abs_rgb_255=.37),
                        dict(max_abs_rgb_255=7.3,mean_abs_rgb_255=.38))
