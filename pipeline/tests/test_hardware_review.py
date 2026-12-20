from pathlib import Path
from scripts import hardware_review as review
import pytest
import numpy as np
from scripts.registration_effect import decompose,summarize


def example():
    packet=dict(**decompose([[.9,.83],[.91,.825]]),index=0,
         shared=[.905,.904],landmark=[2.,2.2],anchors=.35)
    rows=[dict(packet,index=k) for k in range(4)]
    block=dict(summary=summarize(rows,3),rows=rows)
    return dict(fixed=packet,configuration={'panels':{k:{'minimum':3} for k in ('standard','extra')}},
                experiments=dict(standard=block,extra=block))


def test_align_effect_and_visible_changes_are_not_interchangeable():
    example1=example()
    r=review.registration(example1)
    assert r['fixed']['total']==pytest.approx(-.075)
    assert r['standard']['common']==4
    for kind in ('alignment','pixels','total'):
        m=example()
        m['fixed'][kind]+=.02
        with pytest.raises(ValueError):
            review.registration(m)
    m=example()
    m['experiments']['standard']['rows'][2]['matrix'][0][0]=.921
    with pytest.raises(ValueError):
        review.registration(m)


def test_must_present_the_original_scores_and_reserve_gain_separately():
    def panel(a,b):
        return {'profiles':[dict(fit={'cost':a},held={'cost':b},all={'cost':(a+b)*.5})]*2}
    controls=[panel(.1,.08),panel(.08,.085)]
    improvement=review.gains(controls)
    assert improvement['fit']==pytest.approx(.2)
    assert improvement['held']==pytest.approx(-.0625)
    with pytest.raises(ValueError):
        review.gains(controls[:1])


def test_files_are_scoped_and_reverified(tmp_path):
    site=tmp_path/'report'
    site.mkdir()
    model=tmp_path/'scene.blend'
    model.write_bytes(b'actual bytes')
    assert review.ref(site,model,root=tmp_path)['file']=='../scene.blend'
    with pytest.raises(ValueError):
        review.ref(site,model,'invalid',root=tmp_path)
    with pytest.raises(ValueError):
        review.ref(site,Path(__file__),root=tmp_path)
