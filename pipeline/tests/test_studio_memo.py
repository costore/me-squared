"""Only the exact Cycles exposures carry over across lighting study extensions."""
import pytest
from scripts.common import digest,write,read


def pack(tmp_path):
    from scripts.studio_memo import stash
    src=tmp_path/'old'
    dest=tmp_path/'checkpoints/current'
    src.mkdir()
    root=tmp_path/'memo'
    paths={}
    for name in ['source/edit.json','alpha/front.png','alpha/portrait.blend']:
        file=src/name
        file.parent.mkdir(exist_ok=True)
        file.write_text('an image '+name)
        paths[name]=file
    stash(paths,root,'session')
    return root,dest,paths


def test_stage_snapshot_matches_all_bytes_and_is_used_once(tmp_path):
    from scripts.studio_memo import install
    cache,dest,paths=pack(tmp_path)
    assert not install(cache,dest,'other-session') and not dest.exists()
    assert install(cache,dest,'session')
    assert all(digest(dest/k)==digest(f) and not (dest/k).samefile(f) for k,f in paths.items())
    assert not install(cache,dest,'session')
    assert not install(cache,dest.parent/'other','session')


def test_corruption_or_preexisting_workspace_never_loads(tmp_path):
    from scripts.studio_memo import install
    root,dest,paths=pack(tmp_path)
    dest.mkdir(exist_ok=True,parents=True)
    assert not install(root,dest,'session')
    dest.rmdir()
    (root/'raw/alpha/front.png').write_text('junk')
    assert not install(root,dest,'session')
    assert not dest.exists()


@pytest.mark.parametrize('key',['alpha/metrics.json','alpha/changes.json','alpha/compare.log',
                                'alpha/accepted.json','../outsider','/tmp/external','alpha/post/stability.json'])
def test_do_not_copy_old_acceptance_or_untrusted_paths(tmp_path,key):
    from scripts.studio_memo import stash
    src=tmp_path/'photo'
    src.write_text('data')
    with pytest.raises(ValueError):
        stash({key:src},tmp_path/'memo','session')
    assert src.read_text()=='data'
