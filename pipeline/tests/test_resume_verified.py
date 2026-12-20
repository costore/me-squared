"""A short-lived receipt may only help an interrupted, unchanged local run."""
import os
from pathlib import Path
import pytest

from scripts.journal import Journal,signature
from scripts.pipeline import Stage,run


def setup_pending(root):
    book=Journal(root)
    proof=root/'checkpoints/proof.bin'
    key=signature(None,{},[])
    book.start('fit',key)
    proof.write_bytes(b'initial')
    book.finish('fit',[proof],{})
    book.start('studio','pending')
    return book,proof,key


def count_reads(book,monkeypatch):
    calls=[]
    original=book.hashes
    def actual(*a,**k):
        calls.append(True)
        return original(*a,**k)
    monkeypatch.setattr(book,'hashes',actual)
    return calls


@pytest.mark.parametrize('change',['same_size','replacement','link','remove','cache','ledger','ttl','boot','signature'])
def test_pending_reuse_detects_changed_bytes_even_with_same_size_mtime(tmp_path,monkeypatch,change):
    from scripts.resume_verified import Prefix
    book,proof,key=setup_pending(tmp_path)
    reads=count_reads(book,monkeypatch)
    gate=Prefix(book,boot='test-a',clock=lambda:1.)
    assert gate.valid('fit',key) and reads
    reads.clear()
    assert Prefix(book,boot='test-a',clock=lambda:2.).valid('fit',key)
    assert not reads
    old=proof.stat()
    boot='test-a'
    expected=False
    now=2.
    if change in ('same_size','replacement'):
        if change=='replacement':
            proof.rename(proof.with_suffix('.old'))
        proof.write_bytes(b'changed')
        os.utime(proof,ns=(old.st_atime_ns,old.st_mtime_ns))
    elif change=='link':
        new=tmp_path/'proof2'
        proof.rename(new)
        proof.symlink_to(new)
    elif change=='remove':
        proof.unlink()
    elif change=='ledger':
        book.tasks['fit']['products']['checkpoints/proof.bin']['sha256']='9'*64
    elif change=='signature':
        key+='xx'
    elif change=='cache':
        gate.path('fit').write_bytes(b'corrupted')
        expected=True
    elif change=='ttl':
        now=99999.
        expected=True
    elif change=='boot':
        boot='test-b'
        expected=True
    assert Prefix(book,boot=boot,clock=lambda:now).valid('fit',key)==expected
    if change!='signature':
        assert reads


def test_resume_cache_never_issued_when_file_changed_during_validation(tmp_path,monkeypatch):
    from scripts.resume_verified import Prefix
    book,proof,key=setup_pending(tmp_path)
    original=book.valid
    def changed(label,stamp):
        r=original(label,stamp)
        proof.write_bytes(b'changed')
        return r
    monkeypatch.setattr(book,'valid',changed)
    gate=Prefix(book,boot='test-a')
    assert not gate.valid('fit',key)
    assert not gate.path('fit').exists()


def test_only_use_receipts_during_interrupted_continuation_and_not_for_final_verification(tmp_path,monkeypatch):
    monkeypatch.delenv('PORTRAIT_STRICT_HASH',raising=False)
    book,proof,key=setup_pending(tmp_path)
    status={'stop':True}
    reads=[]
    original=Journal.hashes
    def observe(self,paths,*args,**kwargs):
        if proof in paths:
            reads.append(True)
        return original(self,paths,*args,**kwargs)
    monkeypatch.setattr(Journal,'hashes',observe)
    end=tmp_path/'outputs/result'
    def studio():
        if status['stop']:
            raise InterruptedError()
        end.parent.mkdir(parents=True,exist_ok=True)
        end.write_bytes(b'plate')
    stages=[Stage('fit',lambda:pytest.fail('unexpected rerun'),None,lambda:[proof],[],{}),
            Stage('studio',studio,lambda:([end],{}),lambda:[end],[],{})]
    for i in range(2):
        with pytest.raises(InterruptedError):
            run(stages,tmp_path)
    assert len(reads)==1
    monkeypatch.setenv('PORTRAIT_STRICT_HASH','1')
    with pytest.raises(InterruptedError):
        run(stages,tmp_path)
    assert len(reads)==2
    monkeypatch.delenv('PORTRAIT_STRICT_HASH')
    run(stages,tmp_path,to='fit')
    assert len(reads)==3
    status['stop']=False
    run(stages,tmp_path)
    assert len(reads)==3
    run(stages,tmp_path)
    assert len(reads)==4
