import pytest
from scripts.engine import choose


def test_prefer_compatible_host_and_honour_explicit_interpreter(tmp_path):
    opts={'PORTRAIT_TORCH_PYTHON':'/tmp/local-python'}
    action=lambda *_:pytest.fail('Unexpected dependency installation')
    assert choose(tmp_path,opts,lambda _:True,action)=='/tmp/local-python'
    assert choose(tmp_path,{},lambda _:True,action) is None


def test_missing_worker_installs_a_verified_private_cpu_environment_only_once(tmp_path):
    name=tmp_path/'.tools/torch-cpu/bin/python'
    attempts=[]
    def prepare(root):
        attempts.append(root)
        name.parent.mkdir(parents=True)
        name.touch()
    for _ in range(2):
        assert choose(tmp_path,{},lambda p:str(p)==str(name) and name.exists(),prepare)==str(name)
    assert attempts==[tmp_path]


def test_never_claim_a_partial_install_as_ready(tmp_path):
    with pytest.raises(RuntimeError,match='CPU'):
        choose(tmp_path,{},lambda _:False,lambda _:None)
