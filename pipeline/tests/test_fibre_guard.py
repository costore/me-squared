import numpy as np
import pytest
from scripts import fibre_guard as fg


def test_nonlocal_line_is_an_anomaly_even_with_small_total_error():
    rng=np.random.default_rng(25)
    base=rng.uniform(.25,.6,(267,950,3)).astype('f')
    image=np.clip(base+rng.normal(size=base.shape)*.005,0.,1.)
    mask=np.zeros(base.shape[:2],bool)
    mask[22:222,135:808]=True
    image[21:205,78:111]*=.66
    assert not fg.escaped(base,image,mask)['fault']
    for col in range(152,758):
        if col%6<2:
            image[int(152+.15*(col-152)),col]*=.29
    check=fg.escaped(base,image,mask)
    assert check['fault'] and check['columns']>104 and check['bins']>6
    image[:,250:]=base[:,250:]
    assert not fg.escaped(base,image,mask)['fault']


def test_curve_layout_guard_preserves_handedness_and_controls_spatial_support():
    p=np.zeros((4,7,3))
    p[:,:,1]=np.linspace(0.,-1.5,7)
    p[:,:,0]=np.array([-67.,-61.,62.,63.])[:,None]
    r=np.full(p.shape[:2],.047)
    assert fg.check_guides(p,r,[2,2])['length_max']<1.51
    with pytest.raises(ValueError):
        fg.check_guides(p,r,[1,3])
    p[0,-1,0]=70.
    with pytest.raises(ValueError):
        fg.check_guides(p,r,[2,2])


def test_pairing_rejects_changes_in_sample_count_or_light_path_seed():
    a=dict(model='A',resolution=[480,640],box=[137,214,381,517],border=[.1,.7,.2,.8],
           trials=[None],operation='support',common={},seed=341,samples=108)
    b=dict(a,model='B')
    assert fg.compatible(a,b,'CPU','CPU')
    assert not fg.compatible(a,b,'GPU','CPU')
    assert not fg.compatible(a,dict(b,samples=264),'CPU','CPU')
    assert not fg.compatible(a,dict(b,seed=395),'CPU','CPU')
    assert not fg.compatible(a,dict(b,box=[138,214,381,517]),'CPU','CPU')
