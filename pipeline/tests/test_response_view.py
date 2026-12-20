import numpy as np
import pytest
from scripts import response_view as v


def test_response_plot_records_code_difference_in_display_space():
    a=np.full((8,10,3),120*257,dtype='uint16')
    b=a.copy()
    b[:3]+=2*257
    b[3]-=3*257
    data,bar=v.map_changes(a,b)
    assert bar.shape==a.shape and bar.dtype==np.uint8
    assert data['median_code']==pytest.approx(0.)
    assert data['mean_code']==pytest.approx(.375)
    assert data['increased']==pytest.approx(.375)
    assert data['decreased']==pytest.approx(.125)
    assert bar[0,0,2]>bar[0,0,0] and bar[3,0,2]<bar[3,0,0]
    assert np.all(bar[4:]==bar[-1,-1])
    for bad in (b[:4],b[:,:,0],b.astype('uint8')):
        with pytest.raises(ValueError):
            v.map_changes(a,bad)


def test_relative_links_must_resolve_to_checked_scene(tmp_path):
    dest=tmp_path/'reports/studies'
    dest.mkdir(parents=True)
    raw=tmp_path/'checkpoints/v12/a 显示.png'
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b'f')
    from scripts.common import digest
    info=v.local_link(raw,dest,digest(raw),tmp_path)
    assert info.startswith('../../checkpoints/v12/a%20') and ' ' not in info
    with pytest.raises(ValueError):
        v.local_link(raw,dest,'unverified',tmp_path)
    with pytest.raises(ValueError):
        v.local_link(raw,dest,digest(raw),dest)
