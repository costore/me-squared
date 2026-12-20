"""The offline review must show native pixels and separate geometry from image evidence."""
import pytest
import numpy as np
from scripts import canthus_review as v


def test_framed_crops_are_local_to_anatomical_left_and_right_without_reflections():
    sites=np.array([[577.68,781.68],[770.54,787.64]])
    size=[1280,1707]
    box=[518,742,830,827]
    for side in ('L','R'):
        rect=v.crop(sites,side,box,size,size)
        x,y,u,w=rect
        point=sites[0 if side=='R' else 1]
        assert x<point[0]<u and y<point[1]<w
        assert (x<650)==(side=='R') and w-y>=40
        assert np.allclose(v.crop(sites,side,[1020,1400,1670,1654],size,[2560,3414]),
                           2*np.array(rect),atol=1.)
    with pytest.raises(ValueError):
        v.crop(sites,'L',[300,400,410,454],size,size)
    with pytest.raises(ValueError):
        v.crop(sites,'L',box,size,[1280,1400])


def test_join_indicator_reports_every_measured_pose_and_both_eyes():
    rows=[]
    for k in [1.,.55]:
        rows.append([dict(connected=True,throat_mm=.68-.2*k,pinch=.5*k) for i in range(5)])
    r=v.summary({k:rows for k in 'RL'})
    assert r['pinch_ratio']==pytest.approx(.55) and r['views']==10
    assert r['range'][0]==pytest.approx([.48,.48])
    rows[1][0]['connected']=False
    with pytest.raises(ValueError):
        v.summary({k:rows for k in 'RL'})
    with pytest.raises(ValueError):
        v.summary({'R':rows})


def test_loss_is_a_sum_over_same_two_eyes_and_not_a_mean_of_percentages():
    a,b=[dict(cost=x) for x in [.074,.027]],[dict(cost=x) for x in [.054,.026]]
    assert v.gain([a,b])==pytest.approx(.080/.101-1.)
    for invalid in ([a,b[:1]],[a],[a,[b[0],dict(cost=float('nan'))]]):
        with pytest.raises(ValueError):
            v.gain(invalid)
