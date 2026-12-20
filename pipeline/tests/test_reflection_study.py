import numpy as np
import pytest
from scripts import reflection_study as f


def test_an_iris_highlight_preserves_dark_pupil_neither_flat_nor_clipped():
    sample=np.zeros((4,1200))
    sample[1,:43]=5.
    sample[2,:900]=5.
    sample[3,:33]=17.
    cost=f.glint(sample)
    assert cost[1]<min(cost[0],cost[2],cost[3])
    with pytest.raises(ValueError):
        f.glint(sample[:,:3])


def test_spectral_spill_penalizes_concentrated_angular_returns():
    clear=np.full((3,1000),.32)
    clear[1,:25]=3.4
    clear[2,:25]=15.7
    x=f.glass(clear)
    assert x[0]<x[1]<x[2]
    with pytest.raises(ValueError):
        f.glass(np.full((2,100),np.nan))


def test_routing_requires_both_lenses_and_cornea_with_real_directions():
    data=[]
    for side in [0,1]:
        for layer in [0,1,2]:
            for j in range(270):
                data.append([side,layer,.2,.1,0.,0.,0.,0.,-1.,0.])
    rays=np.array(data,float)
    groups=f.subsets(rays)
    assert len(groups)==6 and all(len(x)==270 for x in groups.values())
    for bad in (rays[:-270],rays[:,:9],rays*2):
        with pytest.raises(ValueError):
            f.subsets(bad)
