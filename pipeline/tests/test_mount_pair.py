import numpy as np
import pytest
from scripts.mount_pair import decision,change_only_support


def record(seed,err,face=.9,n=17,device='CPU'):
    return dict(seed=seed,samples=42,device=device,observed=[
        dict(index=i,sface=face,landmarks=err+(i%5)*.06) for i in range(n)])


def test_compare_shared_samples_and_seeds():
    left=[record(i,2.) for i in range(3)]
    right=[record(i,2.+d) for i,d in enumerate([.15,-.07,.11])]
    ok,proof=decision(left,right,.32,.017,13)
    assert ok and np.isclose(proof['median_change_px'],.11)
    assert proof['common']==[17]*3
    assert proof['paired_transforms']==51
    # No majority support for drifting reprojection
    assert not decision(left,[record(i,2.33) for i in range(3)],.32,.017,13)[0]
    assert not decision(left,[record(i,2.,.88) for i in range(3)],.32,.017,13)[0]


def test_reject_mixed_camera_simulations():
    a=[record(i,2.) for i in range(3)]
    for key,val in [('seed',5),('samples',100),('device','GPU')]:
        with pytest.raises(ValueError):
            decision(a,[a[0],dict(a[1],**{key:val}),a[2]],.32,.017,13)
    with pytest.raises(ValueError):
        decision(a,[a[0],record(1,2.,n=6),a[2]],.32,.017,13)
    with pytest.raises(ValueError):
        decision(a[:1],a[:1],.32,.017,13)


def test_support_only():
    a={'quality':162,'optical_scene':{'detailed':{'iris':'a'}}}
    b={'quality':162,'optical_scene':{'detailed':{'iris':'a','tips':{'file':'f','sha':'s'}}}}
    assert change_only_support(a,b)
    assert not change_only_support(a,dict(b,quality=174))
    assert not change_only_support(a,a)
    assert not change_only_support(a,dict(b,groom={}))
    assert 'tips' in b['optical_scene']['detailed']
