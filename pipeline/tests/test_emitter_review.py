"""Optical comparison must use actual measured exposures of the selected lamp."""
import pytest
from scripts import emitter_review as e
from scripts.common import digest,read,write


def doc():
    native=dict(minor_major=.35,fraction=.015,eye=dict(peak=.51,median=.06,near_black=.1))
    result=dict(minor_major=.83,fraction=.008,eye=dict(peak=.66,median=.052,near_black=.1))
    return dict(version='a',reason='confirmed',basis=dict(size=[.204,.088],power=.42),
          chosen=dict(size=[.104,.095],shape='ELLIPSE',power=.42),
          settings=dict(lower=[['ELLIPSE',104,95]]),index=1,
          measurements=dict(repeat=dict(readings=[native,result])),
          retest=dict(passed=True,measurements=[native,result],limits={k:dict(ok=True) for k in e.VIEWS}))


def test_recap_covers_both_exposures_and_derived_geometry():
    row=e.recap(doc())
    assert row['used'] and row['dimensions']==[104,95]
    assert row['fraction']==[.015,.008] and row['peak']==[.51,.66]
    rejected=dict(doc(),chosen=None,reason='angle_checks')
    rejected['retest']['passed']=False
    assert not e.recap(rejected)['used']
    assert e.recap(dict(reason='no_local_improvement',chosen=None)) is None


def test_missing_measurements_do_not_yield_an_accepted_lamp():
    for change in ('view','macro','binding','choice'):
        sample=doc()
        if change=='view':sample['retest']['limits'].pop('left45')
        if change=='macro':sample['measurements']['repeat']['readings'].pop()
        if change=='binding':sample['chosen']['size']=[.1,.02]
        if change=='choice':sample['chosen']=None
        with pytest.raises(ValueError):e.recap(sample)


def test_original_files_camera_and_same_seed_are_mandatory(tmp_path):
    lab=tmp_path/'crop'
    f=lab/'000.png'
    lab.mkdir()
    f.write_bytes(b'native crop')
    meta=f.with_suffix('.json')
    write(meta,dict(version='p212',samples=62,device='GPU',resolution=[1440,880]))
    mark=f.with_suffix('.receipt')
    write(mark,dict(camera=digest(meta),image=digest(f),trial=dict(view='eye'),index=0,seed=52))
    info=e.validate(f,digest(mark),0,'eye','p212',52)
    assert info['samples']==62
    for args in [(0,'front','p212',52),(0,'eye','p211',52),(1,'eye','p212',52),(0,'eye','p212',53)]:
        with pytest.raises(ValueError):e.validate(f,digest(mark),*args)
    write(meta,dict(read(meta),samples=17))
    with pytest.raises(ValueError):e.validate(f,digest(mark),0,'eye','p212',52)


def test_final_report_and_only_report_registers_emitter_gallery():
    from scripts.pipeline import plan
    from scripts.quality_report import TEMPLATE
    layout=plan()
    assert [s.label for s in layout if 'emitter_review.py' in {p.name for p in s.files}]==['report']
    assert 'id="emitterView"' in TEMPLATE.read_text()
