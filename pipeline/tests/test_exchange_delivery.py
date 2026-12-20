"""Bind publication choices to actual glTF payloads and the original native document."""
import os
from types import SimpleNamespace
from pathlib import Path
import pytest
from scripts import exchange_delivery as d
from scripts.common import read,write,digest


def test_profile_names_and_bound_environment(monkeypatch):
    monkeypatch.setenv('PORTRAIT_EXCHANGE_PROFILE','previous')
    names=d.configurations()
    assert len(names)==len(set(names)) and len(names)>=2
    with pytest.raises(RuntimeError):
        with d.chosen(names[0]):
            assert os.getenv('PORTRAIT_EXCHANGE_PROFILE')==names[0]
            raise RuntimeError('interruption')
    assert os.getenv('PORTRAIT_EXCHANGE_PROFILE')=='previous'
    for invalid in ([],['../../other'],[names[0],names[0]],['unknown']):
        with pytest.raises(ValueError):
            d.configurations(invalid)


def test_linking_adds_only_exchange_dependencies(tmp_path):
    from scripts.pipeline import Stage
    original=Stage('glb',lambda:None,lambda:None,lambda:[tmp_path/'d.glb'],[tmp_path/'export.py'],{})
    amended=d.extend(original)
    assert original.files!=amended.files and len(original.files)==1
    assert {p.name for p in amended.files}>=set(['export.py','exchange_delivery.py','portable_optics.py',
        'exchange_meter.py','exchange_proof.py','probe_exchange.py','exchange.html',
        'exchange-optics.json','exchange-proof.json','exchange-meter.json'])
    assert amended.managed()==[tmp_path/'d.glb',d.WORK,d.PAGE]
    other=Stage('studio',None,None,None,[],{})
    assert d.extend(other) is other


def test_stale_variant_never_contributes_to_choice(tmp_path):
    raw=tmp_path/'base.glb'
    source=tmp_path/'input.blend'
    source.write_bytes(b'input')
    raw.write_bytes(b'geometry')
    write(raw.with_suffix('.json'),dict(model=digest(source),sha=digest(raw),tissue={'left':1}))
    assert d.original(raw,source)['tissue']=={'left':1}
    source.write_bytes(b'other')
    with pytest.raises(ValueError):
        d.original(raw,source)
    source.write_bytes(b'input')
    raw.write_bytes(b'geometry?')
    with pytest.raises(ValueError):
        d.original(raw,source)


def test_bounded_feedback_only_follows_previous_verified_winner():
    names=d.configurations()
    runs={}
    def row(value):
        meta=dict(identity=.84,landmarks=2.,delta_e=4.,loss=.13,silhouette=.992)
        doc=dict(versions=dict(native=meta,imported=dict(meta)),
            global_mae=dict(reference=.002,eye=.002,front=.004),
            regions=dict(hair=dict(mean_linear_ratio=[1.07,.993,1.05])))
        return dict(scores=dict(total=value),input=doc)
    iterator=d.proposals(runs)
    for i,key in enumerate(names):
        name,settings,reason=next(iterator)
        assert name==key and reason['parent'] is None
        runs[name]=row(.043+.002*i)
    name,settings,reason=next(iterator)
    assert name=='tuned_1' and reason['parent']==names[0]
    assert settings['tone']['scalp • portable'][0]>d.optics.profile(names[0])['tone']['scalp • portable'][0]
    runs[name]=row(.045)
    with pytest.raises(StopIteration):
        next(iterator)


def test_profile_passed_to_headless_export_is_exact_and_temporary(monkeypatch):
    monkeypatch.delenv(d.ENV,raising=False)
    settings=d.optics.profile()
    settings['tone']['scalp • portable'][0]=4.71
    with d.chosen('tuned_1',settings):
        assert d.optics.current()==settings
    assert d.optics.current()==d.optics.profile()
    assert d.ENV not in os.environ


def test_pipeline_integrates_reimport_before_4k_stage():
    from scripts.pipeline import plan
    steps=plan()
    names=[s.label for s in steps]
    step=steps[names.index('glb')]
    assert d.WORK in step.managed() and d.PAGE in step.managed()
    assert names.index('assembly')<names.index('glb')<names.index('stills')
    assert all(path.is_file() for path in step.files)


def test_glb_report_summarises_actual_error_without_identity_claims():
    from scripts.quality_report import exchange_notes
    scope=dict(profile='tuned_1',profiles=3,frame_error=dict(reference=.007,eye=.009,front=.01),
               regions={'eyes':4.38,'hair':11.08,'beard':3.86},sha='a'*64,triangles=2411002,
               transmission=True,samples=29,identity=.83,delta_e=3.12,proof='tuned_1')
    text=' '.join(exchange_notes(scope))
    for part in ('GLB','tuned_1','4.38','11.08','exchange/index.html','29','0.8300'):
        assert part in text
