import copy
import pytest
from scripts import cross_scale as c


def fixture(changes=(0,)*17):
    n=len(changes)
    def signal(v):
        row=dict(identity=.90,shared=.92,landmark=2.56,skin=3.,dino=.048,ratio=.01,
                 eye=6.6,lip=2.2,pairs=n)
        observations=[dict(index=j,sface=.90+gain,landmarks=2.56) for j,gain in enumerate(v)]
        return dict(row=row,samples=observations)
    return {'a':signal([0.]*n),'b':signal(changes)}


def test_one_detection_outlier_does_not_win_a_release():
    m=fixture([.098,.088]+[.0]*15)
    decision=c.consensus('a',m,m)
    assert decision['best']=='b'
    assert decision['relative']['b']['delta']==pytest.approx(0.)


def test_disagreement_between_two_resolutions_must_be_logged():
    native=fixture([.004]*17)
    plate=fixture([-.004]*17)
    decision=c.consensus('b',native,plate)
    assert decision['best']=='b'
    row=decision['relative']['a']
    assert row['sensor']>0. and row['plate']<0.
    assert abs(row['delta'])<1.e-7


def test_repeated_loss_or_regression_does_not_become_a_tie():
    m=fixture([-.008]*17)
    assert c.consensus('b',m,m)['best']=='a'
    weak=fixture()
    weak['b']['row']['dino']=.091
    result=c.consensus('b',fixture(),weak)
    assert result['best']=='a' and not result['relative']['b']['eligible']


def test_pairs_align_by_probe_id_and_reject_duplicate_or_missing():
    a=fixture()
    b=copy.deepcopy(a)
    b['b']['samples'].reverse()
    assert c.consensus('a',a,b)['pairs']==17
    b['b']['samples'][1]['index']=16
    with pytest.raises(ValueError):
        c.consensus('a',a,b)
    with pytest.raises(ValueError):
        c.consensus('b',fixture([0.]*4),fixture([0.]*4))


def test_final_plate_review_is_ordered_after_calibrated_pose_review():
    from scripts.pipeline import plan
    from scripts.common import ROOT,read
    stages=plan()
    labels=[s.label for s in stages]
    k=labels.index('cross_scale')
    assert labels[k-1]=='capture_review' and labels[k+1]=='studio'
    assert read(ROOT/'configs/delivery.json')['selector']=='cross_scale'
    assert {'render.py','plate_queue.py','stability.py','cross-scale.json'}<={p.name for p in stages[k].files}


def test_plate_reuse_requires_both_current_response_and_settings(tmp_path,monkeypatch):
    from scripts import plates
    monkeypatch.setattr(c,'OUT',tmp_path)
    old=tmp_path/'reviews'/'k'
    current=tmp_path/'reviews'/'calibrated'/'k'
    for cache in (old,current):
        (cache/'renders').mkdir(parents=True)
        (cache/'renders/reference.png').write_bytes(b'frame')
    actual={current,old}
    match={current,old}
    monkeypatch.setattr(c,'registered',lambda p,k:k=='k' and p in actual)
    monkeypatch.setattr(plates,'fresh',lambda image,req:
                        image==req/'renders/reference.png' and req in match)
    assert c.cached_plate('k',lambda p:p)==current
    actual.remove(current)
    assert c.cached_plate('k',lambda p:p)==old
    match.remove(old)
    assert c.cached_plate('k',lambda p:p) is None
    assert c.cached_plate('other',lambda p:p) is None
