import pytest
from scripts import native_pass as n
from scripts.common import read,write


def test_rejection_history_is_append_only(tmp_path):
    folder=tmp_path/'p000_example'
    for i in range(2):
        write(folder/'proof.json',dict(n=i))
        history=n.archive(folder)
        assert history==tmp_path/'rejected'/folder.name/str(i)
        assert not folder.exists()
    for i in range(2):
        assert read(tmp_path/'rejected'/folder.name/str(i)/'proof.json')==dict(n=i)
    assert n.archive(folder) is None


def test_check_operation_rejects_mismatched_curves_or_source(tmp_path):
    root=tmp_path/'previous'
    target=tmp_path/'new'
    root.mkdir()
    (root/'portrait.blend').write_bytes(b'parent test file')
    write(root/'params.json',dict(native=dict(earlier=1)))
    write(target/'changes.json',dict(parent=root.name))
    write(target/'params.json',dict(native=dict(curves=1),inherited=[dict(earlier=1)]))
    (target/'portrait.blend').write_bytes(b'child test file')
    req=n.revision.request(root,target)
    write(target/'prepared.json',dict(input=req,sha=n.digest(target/'portrait.blend'),operations=['curves']))
    assert n.confirm(root,target,'curves')==req
    with pytest.raises(ValueError):
        n.confirm(root,target,'other')
    (root/'portrait.blend').write_bytes(b'different')
    with pytest.raises(ValueError):
        n.confirm(root,target,'curves')
