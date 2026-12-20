"""Portability must be measured without access to the project, source photos or model cache."""
from pathlib import Path
import numpy as np
import pytest
from scripts import isolated_assets as p


def test_one_read_only_asset_and_output_only_in_the_private_process(tmp_path):
    model=tmp_path/'character.blend'
    model.write_bytes(b'BLENDER')
    blender=tmp_path/'application/blender'
    blender.parent.mkdir()
    blender.write_bytes(b'bin')
    out=tmp_path/'images'
    out.mkdir()
    command=p.command('bwrap',blender,model,out,'neutral')
    assert {'--unshare-net','--unshare-pid','--clearenv','--disable-autoexec','--factory-startup'}<=set(command)
    assert str(tmp_path) not in command and str(p.ROOT) not in command
    assert not any(str(p.ROOT/'assets') in a or str(p.MODELS) in a for a in command)
    assert command[command.index(str(model))-1]=='--ro-bind'
    assert command[command.index(str(out))-1]=='--bind'
    assert command.count('--bind')==1
    for k in ('/home','/home/andy','/tmp','/','/root'):
        assert not any(command[i+1]==k for i,item in enumerate(command) if item in ('--bind','--ro-bind'))
    assert '/asset/character.blend' in command
    with pytest.raises(ValueError):
        p.command('bwrap',blender,model,out,'glb')
    with pytest.raises(ValueError):
        p.command('bwrap',blender,model,tmp_path,'edit')


def test_no_blank_file_or_artificially_replaced_pixels_can_pass_the_roundtrip():
    rng=np.random.default_rng(42)
    original=rng.integers(1,65534,(250,180,3),dtype=np.uint16)
    row=p.verify_pixels(original,original)
    assert row['equal'] and row['max_code']==0
    for wrong in (original.astype(np.uint8),original[:-1],original+16):
        with pytest.raises(ValueError):
            p.verify_pixels(original,wrong)
    dark=np.zeros_like(original)
    with pytest.raises(ValueError):
        p.verify_pixels(dark,dark)


def test_mismatch_of_loaded_contents_or_scene_must_block_a_portable_claim():
    src=dict(digest='0'*64,geometry={'quads':56136},scenes=['front','photo'],packed=17,pose=1.)
    assert p.same_asset(src,src)
    assert not p.same_asset(src,dict(src,digest='a'*64))
    assert not p.same_asset(src,dict(src,geometry={'quads':45962}))
    assert not p.same_asset(src,dict(src,pose=0.))
