import numpy as np
import pytest
from scripts import dermal_relief as m


def test_reproducible_recesses_and_colour_channels_in_physical_units():
    small=dict(m.OPT,width=384,mm=12.)
    a,p=m.fabricate(small)
    b,q=m.fabricate(small)
    assert a.dtype==np.uint8 and a.shape==(384,384,3) and p==q
    assert np.array_equal(a,b)
    assert not np.array_equal(a,m.fabricate(dict(small,seed=793))[0])
    # Density and the distribution are generated in mm, independent of image resolution.
    c,l=m.fabricate(dict(small,width=448))
    assert p['count']==l['count']
    assert p['min_distance_mm']>=small['inhibit_mm']*.995
    assert np.max(np.abs(a.mean((0,1))-128.))<1.15
    assert np.max(np.mean((a==0)|(a==255),axis=(0,1)))<.005
    assert np.corrcoef(a[:,:,0].flatten(),a[:,:,1].flatten())[0,1]<-.5


def test_chart_area_is_disjoint_from_nose_band():
    mask=np.array([1.,1.,0.,1.])
    ratio=np.array([0.,.5,0.,1.])
    uv=np.array([[-99.3,-94],[16.,.2],[350.,554.],[2.,-12.]])
    local=np.array([[0.,0.],[11.,.87],[0.,0.],[27.,11.]])
    first,second=m.project(uv,local,mask,ratio)
    assert (first[:2,1]>.15).all() and (second[:,1]<.15).all()
    with pytest.raises(ValueError):
        m.project(uv*3.,local,mask,ratio)
