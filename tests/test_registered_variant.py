import numpy as np
import pytest
from scripts.registered_variant import carry,check_layout


def test_nasal_change_preserves_separate_lip_and_peripheral_relief():
    old=np.arange(90,dtype='f').reshape((-1,3))*.41
    new=old.copy()
    new[16:19,2]+=.58
    shot=np.linspace(-.12,.12,len(old)).astype('f')
    art=np.cos(np.arange(len(old)))*.035
    a,b,info=carry(old,new,shot,art)
    assert np.array_equal(a,shot) and np.array_equal(b,art)
    assert info['shifted']==3 and np.isclose(info['maximum_change_mm'],.58,atol=.00001)
    a,b,info=carry(old,new,shot,art,np.arange(len(old))*.0004)
    assert np.allclose(a,shot)
    assert np.allclose(b,art+np.arange(len(old))*.0004)


def test_bakes_do_not_cross_between_uv_domains():
    q=np.arange(40).reshape(-1,4)
    uv=np.linspace(0.,1.,80).reshape(10,4,2)
    check_layout(q,q.copy(),uv,uv.copy())
    with pytest.raises(ValueError):
        check_layout(q,q[:,::-1],uv,uv)
    with pytest.raises(ValueError):
        check_layout(q,q,uv,uv+.001)


def test_equivalent_parallel_subdivision_roundoff_is_less_than_2_thousandths_of_texel():
    q=np.arange(40).reshape(-1,4)
    uv=np.linspace(0.,1.,80,dtype='f').reshape(10,4,2)
    altered=uv.copy()
    altered[-1,2,1]+=2*np.finfo('f').eps
    check_layout(q,q,uv,altered)
    altered[-1,1,1]-=.005/4096.
    with pytest.raises(ValueError):
        check_layout(q,q,uv,altered)
