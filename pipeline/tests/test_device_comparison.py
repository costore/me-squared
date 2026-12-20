"""Distinguish backend compatibility from independent physical accuracy."""
import numpy as np
import pytest
from scripts import device_comparison as d


def test_disparity_check_has_per_resolution_norm_and_rejects_invalid_maps():
    a=np.arange(3*18*22,dtype=float).reshape(3,18,22)
    b=a+5.
    rows=d.compare_depth(a,b)
    assert len(rows)==3 and rows[0]['correlation']==pytest.approx(1.)
    assert rows[2]['max_absolute']==5 and rows[1]['relative_rmse']>0.
    for bad in (a[:2],a.reshape(3,22,18),np.full_like(b,np.inf),np.ones_like(a)):
        with pytest.raises(ValueError):
            d.compare_depth(a,bad)


def test_only_identical_topology_and_uv_order_are_compared():
    points=np.arange(12,dtype=float).reshape(-1,3)
    src=dict(v=points,q=np.array([[0,1,2,3]]),uv=np.arange(8).reshape(1,4,2))
    assert d.geometry(src,dict(src,v=points+[.03,.04,0.]))['peak_mm']==pytest.approx(.05)
    for invalid in [dict(src,q=src['q'][:,::-1]),dict(src,v=points[1:]),
                    dict(src,uv=src['uv']*.6),dict(src,v=points*np.nan)]:
        with pytest.raises(ValueError):
            d.geometry(src,invalid)


def test_cpu_test_cannot_reuse_the_accelerated_worker():
    env=dict(render={'cycles':'CPU'})
    depth=dict(name='Depth-Anything-V2-Small-hf',device='CPU',torch='2.11.0+cpu',hip=None)
    assert d.backends(env,depth,{'CPU'},True)
    assert not d.backends(env,depth,{'CPU','GPU'},True)
    assert not d.backends(env,dict(depth,hip='7.0'),{'CPU'},True)
    assert not d.backends(dict(render={'cycles':'HIP'}),depth,{'GPU'},False)
    assert d.backends(dict(render={'cycles':'HIP'}),dict(depth,device='Radeon 8060S Graphics',hip='7.0'),{'GPU'},False)
