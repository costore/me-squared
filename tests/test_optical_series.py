import pytest
from scripts.common import read,write,digest
from scripts import optical_series


def test_partial_multi_exposure_series_must_be_complete_with_identical_camera(tmp_path):
    doc=tmp_path/'plan.json'
    write(doc,dict(trials=[{},{}]))
    rows=[]
    for i in range(2):
        path=tmp_path/f'{i:03d}.png'
        path.write_bytes(bytes([i,18]))
        rows.append(dict(number=i,plan=digest(doc),sha=digest(path),device='CPU',lens=47.23,position=[1.,2.,3.]))
    assert optical_series.check(tmp_path,rows)
    assert not optical_series.check(tmp_path,[rows[0],dict(rows[1],device='GPU')])
    for invalid in [rows[:1],rows[::-1],[rows[0],dict(rows[1],lens=44.2)]]:
        with pytest.raises(ValueError):
            optical_series.check(tmp_path,invalid)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError):
        optical_series.check(tmp_path,rows)
