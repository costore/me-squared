import pytest
from scripts.common import write,digest
from scripts.assembly import resume_scene,quality,select


def test_scene_cache_requires_a_verified_pair_of_mesh_and_scene_hashes(tmp_path):
    edit=tmp_path/'digital_human.blend'
    edit.write_bytes(b'packed scene test')
    record=tmp_path/'edit.json'
    stamp=dict(parent='abc',studio='led')
    assert not resume_scene(tmp_path,'edit',stamp)
    write(record,dict(sha=digest(edit),origin=stamp,file=edit.name))
    assert resume_scene(tmp_path,'edit',stamp)
    assert not resume_scene(tmp_path,'edit',dict(parent='def',studio='led'))
    edit.write_bytes(b'revised')
    assert not resume_scene(tmp_path,'edit',stamp)


def test_camera_budget_preserves_resolution_but_modulates_region_working_set():
    cfg=dict(long_edge=4096,samples=64)
    shot=dict(view='front',multiplier=1.5)
    tiles=dict(edge=1260,overlap=36)
    high=quality(cfg,shot,tiles,35*1024**3,True)
    low=quality(cfg,shot,tiles,8*1024**3,False)
    assert high['edge']==low['edge']==4096
    assert high['maximum']>low['maximum'] and high['samples']>=low['samples']>0


def test_rejected_or_unscreened_version_cannot_become_published_by_pointer(tmp_path):
    work=tmp_path/'final'
    work.mkdir()
    write(tmp_path/'answer.json',dict(best='final'))
    write(work/'changes.json',dict(result={},accepted=False))
    with pytest.raises(ValueError):
        select(tmp_path,'answer')
    write(work/'changes.json',dict(result={'loss':.14},accepted=True))
    with pytest.raises(ValueError):
        select(tmp_path,'answer')
    (work/'portrait.blend').write_bytes(b'not enough on its own')
    write(work/'metrics.json',dict(loss=.14))
    with pytest.raises(ValueError):
        select(tmp_path,'answer')
