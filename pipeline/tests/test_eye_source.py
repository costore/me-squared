"""A spotlight on the iris is a physical lamp. No image layers are used at render time."""
import numpy as np
import pytest
from scripts import eye_source as e


def panel():
    return dict(location=[0.,-.73,.11],color=[.98,.99,1.],size=[.093,.053],power=.51)


def test_existing_photographic_eye_lamp_is_reformed_without_moving_or_tinting_it():
    profile=dict(eyelight=panel())
    settings=e.candidates(profile)
    assert len(settings)>5 and settings[0]==panel()
    assert e.candidates({})==[]
    assert profile==dict(eyelight=panel())
    for other in settings[1:]:
        assert other['shape'] in ('RECTANGLE','ELLIPSE')
        assert min(other['size'])>.02 and max(other['size'])<.14
        assert other['color']==panel()['color']
        assert other['power']==panel()['power']
        assert other['location']==panel()['location']


def test_measured_round_highlight_retains_iris_and_rejects_clipped_or_dark_glints():
    y,x=np.mgrid[-64:65,-64:65]
    iris=x*x+y*y<59**2
    def sample(a,b,value=.71):
        z=.064+np.sin(y)*.012
        z[(x/a)**2+(y/b)**2<1]=value
        return e.quality(np.repeat(z[...,None],3,axis=2).astype('f'),iris)
    one=sample(7,6)
    assert one['eligible']
    assert not sample(7,6,.99)['eligible']
    assert not sample(7,6,.111)['eligible']
    assert not sample(29,22)['eligible']
    assert one['loss']<sample(17,3)['loss']
    with pytest.raises(ValueError):e.quality(np.zeros((129,129,3)),iris&False)


def test_lower_light_is_calibrated_in_its_own_physical_size_range():
    lower=dict(panel(),location=[-.07,-.74,-.28],size=[.204,.088])
    spec=dict(eyelight=panel(),companion=lower)
    series=e.candidates(spec,which='companion')
    assert len(series)>=11 and series[0]==lower
    assert all(max(p['size'])>.082 and min(p['size'])>.055 and p['location']==lower['location'] for p in series)
    assert all(p['power']==lower['power'] and p['color']==lower['color'] for p in series)
    assert e.candidates(dict(eyelight=panel()),which='companion')==[]
    with pytest.raises(ValueError):e.candidates(spec,which='Softbox')


def case(cost):
    return dict(eligible=True,loss=cost,fraction=.012,minor_major=.81,clipped=0,
                eye=dict(peak=.61,median=.055,active=.042,cluster=.017,near_black=.076,cost=0.))


def test_final_light_requires_separate_exposure_and_a_sufficient_iris_improvement():
    native=case(.39)
    better=case(.13)
    assert e.improved(native,better)
    assert not e.improved(native,case(.38))
    assert not e.improved(native,dict(better,eligible=False))
    for k,value in [('cost',.02),('near_black',.19),('median',.025),('active',.16),('cluster',.12)]:
        modified=dict(better,eye=dict(better['eye'],**{k:value}))
        assert not e.improved(native,modified)
    assert e.nominate([native,case(.32),better,case(.15)])==2
    assert e.nominate([native,dict(better,eligible=False)]) is None


def test_rejection_on_any_unqualified_angle_or_optical_regression():
    outer={view:dict(ok=True) for view in e.VIEWS}
    checks=dict(edges=True,glare=True,preserved=True)
    assert e.gate(True,outer,checks)
    assert not e.gate(False,outer,checks)
    for view in outer:
        assert not e.gate(True,dict(outer,**{view:dict(ok=False)}),checks)
    assert not e.gate(True,{'front':dict(ok=True)},checks)
    for k in checks:
        assert not e.gate(True,outer,dict(checks,**{k:False}))


def test_missing_lower_panel_preserves_profile_and_has_a_replayable_reason(tmp_path):
    from scripts.common import write,read,digest
    raw=tmp_path/'unmodified.blend'
    raw.write_bytes(b'proof bytes')
    folder=tmp_path/'p100'
    choice=tmp_path/'choice.json'
    write(choice,dict(best='basic',profile=dict(name='basic')))
    lab=tmp_path/'measure'
    item=e.study(raw,folder,choice,lab,True)
    assert item['source']==digest(raw) and item['chosen'] is None
    assert item['reason']=='no_companion'
    assert item==e.study(raw,folder,choice,lab)
    write(choice,dict(best='wrong',profile=dict(name='wrong')))
    with pytest.raises(ValueError):e.study(raw,folder,choice,lab)


def test_replay_retains_exact_trial_and_all_full_frame_checks(tmp_path,monkeypatch):
    from scripts.common import write,read
    choice=tmp_path/'choice.json'
    lamp=panel()
    lamp['size']=[.204,.088]
    settings=dict(best='basic',profile=dict(name='basic',companion=lamp))
    write(choice,settings)
    model=tmp_path/'test.blend'
    model.write_bytes(b'fixture')
    version=tmp_path/'p216'
    lab=tmp_path/'measure'
    def expose(model,folder,shot,lights,views=('eye',),render=False,**kw):
        assert kw['which']=='companion'
        rows={}
        for k in views:
            rows[k]=[]
            for i,p in enumerate(lights):
                path=folder/(k+str(i)+'.png')
                write(path.with_suffix('.receipt'),dict(id=i,key=k,light=p))
                rows[k].append(path)
        return rows
    monkeypatch.setattr(e,'expose',expose)
    monkeypatch.setattr(e,'observe',lambda file,*args:case(.11 if file.stem=='eye1' else .39))
    monkeypatch.setattr(e,'compare',lambda *a:dict(passed=True))
    result=e.study(model,version,choice,lab,True)
    assert result['chosen']==e.candidates(settings['profile'],which='companion')[1]
    assert result['reason']=='confirmed'
    assert e.study(model,version,choice,lab)==result
    monkeypatch.setattr(e,'compare',lambda *a:dict(passed=False))
    with pytest.raises(ValueError):e.study(model,version,choice,lab)
    rejected=e.study(model,version,choice,lab,True)
    assert rejected['chosen'] is None and rejected['reason']=='angle_checks'
