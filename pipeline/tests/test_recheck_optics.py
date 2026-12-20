from scripts import recheck_optics as r
import pytest


def test_optional_replay_guard_keeps_master_and_installed_archive_separate(tmp_path):
    root=tmp_path/'project'
    work=root/'checkpoints/rehearsal/spares'
    work.mkdir(parents=True)
    assert r.valid_location(root,work)==work
    raw=root/'assets'
    raw.mkdir()
    link=work/'bad'
    link.symlink_to(raw)
    for invalid in (root,work.parent,raw,root/'outputs',link):
        with pytest.raises(ValueError):
            r.valid_location(root,invalid)


def test_replay_requires_same_parent_and_no_broken_glass():
    old=dict(closed=True,missing=[],unintended=[1,2,3],inspected=[0]*253,contacts=28,
               source=dict(parent='abc'))
    new=dict(old,unintended=[])
    assert r.accept('abc',old,True)
    assert r.accept('abc',new,False)
    for delta in [dict(source={'parent':'def'}),dict(inspected=[0]*252),dict(closed=False),
                  dict(unintended=[5]),dict(missing=[1]),dict(contacts=26)]:
        with pytest.raises(ValueError):
            r.accept('abc',dict(new,**delta),False)
