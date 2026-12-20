"""Use registration sensitivity and evidence from several metrics in the final capture review."""
import numpy as np
import pytest
from scripts import capture_review as c
from scripts.common import write


def good(**kw):
    return dict(dict(identity=.90,shared=.918,landmark=2.57,skin=3.21,dino=.0486,pairs=17,
                     eye=6.7,lip=2.1,ratio=.107),**kw)


def test_stable_recent_change_can_tie():
    v={'earlier':good(),'ear':good(identity=.8999),'tufts':good(landmark=2.585)}
    result=c.rank(v)
    assert result['best']=='tufts'
    assert result['stable_tail']==2


def test_regressions_are_not_kept_for_one_metric():
    v={'old':good(),'shiny':good(identity=.901,dino=.075,skin=4.25),'bad':good(identity=.854,skin=.7,dino=.014)}
    pick=c.rank(v)
    assert pick['best']=='old'
    assert not pick['detail']['bad']['eligible']
    assert 'identity' in pick['detail']['bad']['blocked']


def test_real_gain_identified_and_nonfinite_rejected():
    v={'old':good(),'new':good(shared=.924,dino=.045,skin=2.8,landmark=2.43)}
    pick=c.rank(v)
    assert pick['best']=='new' and pick['stable_tail']==0
    for val in (good(dino=np.nan),good(pairs=0)):
        with pytest.raises(ValueError):
            c.rank(dict(bad=val))


def test_walk_uses_parent_links_skips_rejected_and_detects_cycles(tmp_path):
    for k,parent,accepted in [('p913','p045',True),('p045','p501',False),('p501',None,True)]:
        write(tmp_path/k/'changes.json',dict(parent=parent,accepted=accepted))
        write(tmp_path/k/'params.json',dict(material=dict(rebaked=True)))
    assert c.ancestry(tmp_path,'p913',5)==['p501','p913']
    write(tmp_path/'p501/changes.json',dict(parent='p913',accepted=True))
    with pytest.raises(ValueError):
        c.ancestry(tmp_path,'p913',5)
    with pytest.raises(ValueError):
        c.ancestry(tmp_path,'../p501',4)


def test_captured_selection_is_used_by_publication():
    from scripts.pipeline import plan
    from scripts.common import read,ROOT
    names=[v.label for v in plan()]
    i=names.index('capture_review')
    assert names[i-1]==c.OPT['input']
    assert read(ROOT/'configs/delivery.json')['selector']==names[i+1]=='cross_scale'
    assert names[i+2]=='studio'
