import pytest
from scripts import alt_stills as a
from scripts.common import digest


def test_decision_requires_consistent_full_image_and_candidate_poses():
    pose={k:1. for k in a.FIXED}
    assert a.registered(pose,dict(pose,device='CPU'))
    for k in pose:
        assert not a.registered(pose,{**pose,k:0.})
    assert not a.registered(pose,{})


def test_badged_stills_cannot_overwrite_an_earlier_proof(tmp_path):
    src=tmp_path/'source'
    src.mkdir()
    model=src/'original.blend'
    target=tmp_path/'offer'
    model.write_bytes(b'head')
    with pytest.raises(ValueError):
        a.package(target,{'edited.blend':(model,digest(model))},False)
    assert not target.exists()
    files={'edited.blend':(model,digest(model))}
    a.package(target,files,True)
    a.package(target,files,True)
    assert (target/'edited.blend').read_bytes()==b'head'
    model.write_bytes(b'changed')
    with pytest.raises(ValueError):
        a.package(target,files,True)
    with pytest.raises(ValueError):
        a.package(target,{'edited.blend':(model,digest(model))},True)
    assert (target/'edited.blend').read_bytes()==b'head'


def test_relative_package_names_only(tmp_path):
    f=tmp_path/'origin'
    f.write_bytes(b'framed')
    for k in ['../a','/tmp/unsafe','side/../../take']:
        with pytest.raises(ValueError):
            a.package(tmp_path/'option',{k:(f,digest(f))},True)
