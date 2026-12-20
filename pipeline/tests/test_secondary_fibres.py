import numpy as np
import pytest
from scripts import secondary_fibres as f


def starting():
    p=np.zeros((44,9,3),'f')
    p[:,:,0]=np.arange(9)
    r=np.full(p.shape[:2],.024,'f')
    c=np.ones(len(p),'f')
    return p,r,c


def treatment(idx):
    p,r,c=starting()
    p[idx,4:,1]=.15
    mask=np.zeros(len(p),'f')
    mask[idx]=.72
    return p,r,c,mask


def test_join_regions_only_on_their_calibrated_physical_curves():
    p,r,c=starting()
    q,w=f.merge(p,r,c,[treatment([0,2]),treatment([6,8])])
    assert np.array_equal(q[:,0],p[:,0])
    assert np.array_equal(np.where(w)[0],[0,2,6,8])
    assert np.array_equal(q[2],treatment([2])[0][2]) and np.array_equal(q[3],p[3])
    with pytest.raises(ValueError):
        f.merge(p,r,c,[treatment([0,1]),treatment([1,3])])


@pytest.mark.parametrize('error',['root','pigment','radius','bounds','nonlocal'])
def test_no_double_darkening_or_uncalibrated_shape_changes(error):
    sample=treatment([3,4])
    if error=='bounds':
        sample[3][2]=1.1
    elif error=='root':
        sample[0][3,0,0]+=.002
    elif error=='radius':
        sample[1][3,8]=.05
    elif error=='pigment':
        sample[2][4]=.1
    else:
        sample[0][1,3,0]+=.25
    with pytest.raises(ValueError):
        f.merge(*starting(),[sample])


def test_only_confirmed_geometry_can_change_a_curve_with_a_zero_lobe():
    section=treatment([1])
    section[3][1]=0.
    with pytest.raises(ValueError):
        f.merge(*starting(),[section])
