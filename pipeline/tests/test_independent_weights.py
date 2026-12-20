from pathlib import Path
import bz2,hashlib
import pytest
from scripts import independent_weights as w


def test_extractor_never_trusts_a_changed_or_incomplete_archive(tmp_path):
    sha=lambda b:hashlib.sha256(b).hexdigest()
    payload=b'test record for archive validation only. '*17
    pack=bz2.compress(payload)
    spec=dict(name='test.dat',size=len(payload),archive_size=len(pack),sha256=sha(payload),archive=sha(pack))
    src=tmp_path/'test.dat.bz2'
    src.write_bytes(pack)
    dest=tmp_path/'test.dat'
    w.install(src,dest,spec)
    assert dest.read_bytes()==payload
    dest.write_bytes(payload[:-1])
    with pytest.raises(ValueError):
        w.install(src,dest,spec)
    for change in [dict(size=1),dict(sha256='a'*64),dict(archive='b'*64),dict(archive_size=1)]:
        with pytest.raises(ValueError):
            w.install(src,tmp_path/'missing.dat',dict(spec,**change))
        assert not (tmp_path/'missing.dat').exists()


def test_offline_request_cannot_query_the_network(tmp_path,monkeypatch):
    monkeypatch.setenv('PORTRAIT_OFFLINE','1')
    monkeypatch.setattr(w.subprocess,'run',lambda *a,**kw:pytest.fail('Unexpected network access'))
    with pytest.raises(FileNotFoundError):
        w.prepare(tmp_path/'empty',tmp_path/'missing')
