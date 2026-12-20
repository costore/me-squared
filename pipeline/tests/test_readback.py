"""Exercise the case where the stable disk file disagrees with repeated cached reads."""
import os
import pytest
from scripts.journal import Journal


def ledger(root):
    book=Journal(root)
    a=root/'checkpoints'/'a.blend'
    b=root/'checkpoints'/'b.blend'
    a.parent.mkdir()
    a.write_bytes(b'first')
    b.write_bytes(b'other')
    book.start('source','key')
    book.finish('source',[a,b],dict())
    return book,a,b


def test_partial_cache_recheck_never_changes_the_ledger(tmp_path,monkeypatch):
    book,a,b=ledger(tmp_path)
    raw=book.ledger.read_bytes()
    checked=[]
    original=book.hashes
    def cached(paths,workers=None):
        values=original(paths,workers)
        if not checked:
            values['checkpoints/a.blend']['sha256']='0'*64
        return values
    monkeypatch.setattr(book,'hashes',cached)
    def refresh(fd,start,length,policy):
        assert os.fstat(fd).st_ino==a.stat().st_ino
        assert (start,length,policy)==(0,0,os.POSIX_FADV_DONTNEED)
        checked.append('a')
    monkeypatch.setattr(os,'posix_fadvise',refresh)
    assert book.valid('source','key')
    assert checked==['a']
    assert book.ledger.read_bytes()==raw


def test_actual_same_length_difference_is_never_accepted(tmp_path,monkeypatch):
    book,a,b=ledger(tmp_path)
    raw=book.ledger.read_bytes()
    a.write_bytes(b'fIrst')
    assert not book.valid('source','key')
    monkeypatch.setattr(os,'posix_fadvise',lambda *args: (_ for _ in ()).throw(OSError()))
    assert not book.valid('source','key')
    assert book.ledger.read_bytes()==raw


def test_change_during_refresh_is_detected_even_on_another_file(tmp_path,monkeypatch):
    book,a,b=ledger(tmp_path)
    a.write_bytes(b'fIrst')
    def changed(*args):
        a.write_bytes(b'first')
        b.write_bytes(b'oTHER')
    monkeypatch.setattr(os,'posix_fadvise',changed)
    assert not book.valid('source','key')
    assert b.read_bytes()==b'oTHER'


def test_direct_read_accepts_only_the_actual_hash_even_for_unaligned_lengths(tmp_path):
    import hashlib
    from scripts.readback import check
    import json
    book,a,b=ledger(tmp_path)
    a.write_bytes(b'x'*131074)
    meta={'sha256':hashlib.sha256(a.read_bytes()).hexdigest(),'bytes':a.stat().st_size}
    assert check(a,meta)['bytes']==131074
    assert check(b,book.tasks['source']['products']['checkpoints/b.blend'])['mode'] in ('direct','fresh')
    for mismatch in [dict(meta,bytes=7),dict(meta,sha256='0'*64)]:
        with pytest.raises(ValueError):
            check(a,mismatch)
    assert json.loads(book.ledger.read_text())==book.tasks


def test_final_readback_distinguishes_cache_from_storage_without_replacing_evidence(tmp_path,monkeypatch):
    from scripts import readback as r
    book,a,b=ledger(tmp_path)
    data=book.tasks['source']['products']['checkpoints/a.blend']
    underlying=r.digest
    monkeypatch.setattr(r,'digest',lambda x:'bad')
    with pytest.raises(ValueError):r.check(a,data)
    monkeypatch.setattr(r,'digest',underlying)
    assert r.check(a,data)['sha256']==data['sha256']


def test_direct_io_not_supported_is_disclosed_in_receipt(tmp_path,monkeypatch):
    import errno
    from scripts import readback as r
    book,a,b=ledger(tmp_path)
    data=book.tasks['source']['products']['checkpoints/a.blend']
    def fail(path):
        raise OSError(errno.EINVAL,'This filesystem does not support direct IO')
    monkeypatch.setattr(r,'direct',fail)
    assert r.check(a,data)['mode']=='fresh'
    def ioerr(path):
        raise OSError(errno.EIO,'Storage failure')
    monkeypatch.setattr(r,'direct',ioerr)
    with pytest.raises(OSError):r.check(a,data)
