from pathlib import Path
import json
import pytest
from scripts.pipeline import Stage,run
from scripts.adopt_checkpoints import register,verify_sources


def test_selecting_precomputed_work_is_explicit_and_validated(tmp_path):
    signal=tmp_path/'file.txt'
    signal.write_text('landmarks')
    forward=[]
    validates=[]
    def check():
        validates.append(True)
        return [signal],{'precondition':'measured'}
    stages=[Stage('photos',lambda: forward.append(True),check,lambda:[],[],{})]
    register(stages,tmp_path,'photos')
    assert validates and not forward
    journal=run(stages,tmp_path)
    assert not forward
    assert journal.tasks['photos']['origin']=='validated_precomputed'
    signal.write_text('new landmarks')
    with pytest.raises(ValueError):
        register(stages,tmp_path,'photos')
    assert not forward


def test_refuse_incomplete_outputs_and_dependencies_before_resume(tmp_path):
    missing=tmp_path/'absent.npy'
    stages=[Stage('fit',None,lambda:([missing],{}),lambda:[],[],{})]
    with pytest.raises(ValueError):
        register(stages,tmp_path,'fit')
    journal=tmp_path/'checkpoints/stages.json'
    assert not journal.exists() or not json.loads(journal.read_text()).get('fit',{}).get('status')=='complete'
    with pytest.raises(ValueError):
        register(stages,tmp_path,'unknown')


def test_different_photo_set_never_adopts_a_previous_portrait(tmp_path):
    from scripts.common import digest
    a=tmp_path/'a.jpg'
    a.write_text('source data')
    records=[dict(file='a.jpg',sha256=digest(a))]
    verify_sources([a],records,tmp_path)
    b=tmp_path/'b.jpg'
    b.write_text('another view')
    with pytest.raises(ValueError):
        verify_sources([a,b],records,tmp_path)
    a.write_text('replacement')
    with pytest.raises(ValueError):
        verify_sources([a],records,tmp_path)
