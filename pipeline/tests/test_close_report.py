from scripts import close_report as cr
from scripts.common import digest
import pytest


def test_proof_path(tmp_path):
    f=tmp_path/'trial.png'
    a=tmp_path/'original.png'
    f.write_bytes(b'trial')
    a.write_bytes(b'original')
    evidence=dict(after=digest(f),before=digest(a))
    assert cr.paired(a,f,evidence)==(a,f)
    with pytest.raises(ValueError):
        cr.paired(f,a,evidence)
    with pytest.raises(ValueError):
        cr.paired(a,f,evidence,approved=False)
    f.write_bytes(b'changed')
    with pytest.raises(ValueError):
        cr.paired(a,f,evidence)


def test_writes_in_evidence_dir(tmp_path):
    cr.markdown(tmp_path,'Proof')
    assert (tmp_path/'summary.md').read_text()=='Proof\n'
    with pytest.raises(ValueError):
        cr.markdown(tmp_path,'')


def test_hdr_shot_match_includes_model(tmp_path,monkeypatch):
    from scripts.common import write
    monkeypatch.setattr(cr,'ROOT',tmp_path)
    for name in ['metrics.json','portrait.blend','matched.png','matched.json','recipe.json','comparison.png']:
        (tmp_path/name).write_bytes(name.encode())
    sha=lambda name:digest(tmp_path/name)
    write(tmp_path/'exposure.json',dict(reopened=True,device='CPU',source=sha('recipe.json'),
         model=sha('portrait.blend'),image=sha('matched.png'),meta=sha('matched.json')))
    inputs=dict(exposure=sha('exposure.json'),measurement=sha('metrics.json'),panels=sha('comparison.png'))
    assert cr.hdr_frame(dict(source='.',inputs=inputs))==tmp_path/'matched.png'
    (tmp_path/'portrait.blend').write_bytes(b'changed')
    with pytest.raises(ValueError):
        cr.hdr_frame(dict(source='.',inputs=inputs))
