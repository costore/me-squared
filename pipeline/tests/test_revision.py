from scripts import revision as r
from scripts.common import write,digest
import pytest


def test_packed_revision_is_invalidated_by_a_changed_parent_or_non_matching_steps(tmp_path):
    base=tmp_path/'p00_base'
    out=tmp_path/'p01_second'
    base.mkdir()
    out.mkdir()
    for d in base,out:
        (d/'portrait.blend').write_bytes(b'BLENDERplaceholder-for-file-hashes')
        write(d/'params.json',dict(quality=178))
    write(out/'changes.json',dict(parent=base.name))
    req=r.request(base,out)
    assert not r.reusable(out,req)
    write(out/'prepared.json',dict(input=req,sha=digest(out/'portrait.blend')))
    assert r.reusable(out,req)
    (base/'portrait.blend').write_bytes(b'new bytes')
    assert not r.reusable(out,r.request(base,out))
    write(out/'changes.json',dict(parent='p00_other'))
    with pytest.raises(ValueError):
        r.request(base,out)


def test_reject_undocumented_native_edits_before_opening_blender():
    assert r.edits({'native':{'epithelium':[.06,.02,.12,.59]}})==['epithelium']
    with pytest.raises(ValueError):
        r.edits({'native':{'run_script':'temporary.py'}})
    with pytest.raises(ValueError):
        r.edits({})


def test_native_search_keeps_archive_of_unconfirmed_calibrations(monkeypatch,tmp_path):
    from scripts.common import read
    monkeypatch.setattr(r,'WORK',tmp_path)
    write(tmp_path/'parent.json',dict(best='p15_before'))
    def measure(*args):
        write(tmp_path/'p16_glass/measure.json',{'per_layer':[1,2,3]})
        raise ArithmeticError('No generalization')
    monkeypatch.setattr(r,'trial',measure)
    result=r.search('parent','glass','p16_glass',None,None,'eye',errors=(ArithmeticError,))
    assert result==read(tmp_path/'glass.json')
    assert result['best']=='p15_before' and result['skipped']
    assert read(tmp_path/'rejected/p16_glass/0/measure.json')['per_layer']==[1,2,3]
    assert r.edits({'native':{'strips':{}}})==['strips']


def test_final_console_line_uses_actual_choice_after_local_rejection(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(r,'WORK',tmp_path)
    write(tmp_path/'previous.json',dict(best='p160_rim'))
    monkeypatch.setattr(r,'trial',lambda src,*args:src)
    result=r.search('previous','beard','p164_lustre',None,None,'eye')
    assert result['best']=='p160_rim'
    text=capsys.readouterr().out.strip().splitlines()
    assert text and 'selected p160_rim' in text[-1] and 'p164_lustre' in text[-1]
