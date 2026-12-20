"""Reject edits after the rear calibration, even if the replacement files are valid."""
from dataclasses import replace
import pytest
from scripts.common import digest,read,write
from scripts import rear_release as release
from scripts.pipeline import Stage


def example(p,chosen):
    folder=p/'primary'
    scene=folder/'digital_human.blend'
    decision=p/'rear/decision.json'
    folder.mkdir()
    scene.write_bytes(b'fixture')
    write(decision,dict(chosen=chosen,profile='p100',source=digest(scene)))
    meta=dict(version='p100',sha=digest(scene),objects=132,verified=['ASSET_OK 0','MATERIAL_OK 1'],
              file=scene.name,origin=dict(material='a'))
    write(folder/'edit.json',meta)
    return meta,decision


def test_source_is_bound_to_the_actual_edit_and_paired_decision(tmp_path):
    row,decision=example(tmp_path,dict(watts=3.,position=[0,.5,.056]))
    audit=release.link(tmp_path,'edit')
    assert audit['choice']==read(decision)['chosen']
    assert audit['parent']==row['sha'] and audit['decision']==digest(decision)
    assert audit['objects']==row['objects']+1
    with pytest.raises(ValueError):
        write(decision,dict(read(decision),profile='p18'))
        release.link(tmp_path,'edit')


def test_rejected_trial_keeps_unmodified_model_and_counts(tmp_path):
    row,decision=example(tmp_path,None)
    audit=release.link(tmp_path,'edit')
    assert audit['objects']==row['objects'] and audit['choice'] is None
    (tmp_path/'primary/digital_human.blend').write_bytes(b'edit')
    with pytest.raises(ValueError):
        release.link(tmp_path,'edit')


def test_sculpt_and_edit_have_one_calibration(tmp_path):
    row,decision=example(tmp_path,dict(watts=1.2))
    sculpt=tmp_path/'primary/digital_human_sculpt.blend'
    sculpt.write_bytes(b'other')
    write(sculpt.parent/'sculpt.json',dict(row,sha=digest(sculpt),file=sculpt.name))
    actual=release.link(tmp_path,'sculpt')
    assert actual['parent']==digest(sculpt) and actual['decision']==digest(decision)
    write(decision,dict(read(decision),source=digest(sculpt)))
    with pytest.raises(ValueError):
        release.link(tmp_path,'sculpt')


def test_assembly_tracks_all_rear_inputs_without_changing_lighting_search():
    stage=Stage('studio',None,None,None,[],{})
    assert release.extend(stage) is stage
    basic=replace(stage,label='assembly')
    richer=release.extend(basic)
    names={f.name for f in richer.files}
    assert {'rear-fill.json','rear_release.py','probe_rear_release.py','rear_fill.py',
            'probe_rear_fill.py','blender_rear.py'}<=names
    assert all(f.is_file() for f in richer.files)
    assert richer.validate and richer.managed==basic.managed


def test_pipeline_installs_panel_before_binding_and_preserves_other_stages(monkeypatch):
    from scripts import neutral_publish as neutral
    from scripts.pipeline import plan
    layout={s.label:s for s in plan()}
    assert 'rear_release.py' in {p.name for p in layout['assembly'].files}
    for key in ['studio','cross_scale','glb','turntable']:
        assert 'rear_release.py' not in {p.name for p in layout[key].files}
    mark=[]
    monkeypatch.setattr(release,'prepare',lambda *a:mark.append(a))
    class Stop(Exception):
        pass
    def after(*args):
        assert mark==[('source','profile','textures',neutral.WORK)]
        raise Stop()
    monkeypatch.setattr(neutral,'materialize',after)
    with pytest.raises(Stop):
        neutral.install('source','profile','textures')


def test_companion_is_included_in_the_blender_reopen_inventory(tmp_path):
    row,_=example(tmp_path,dict(watts=.032,nape=dict(watts=.01)))
    assert release.link(tmp_path,'edit')['objects']==row['objects']+2
