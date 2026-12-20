"""Mathematical and privacy checks; file-level tests use the actual dlib models separately."""
import numpy as np
import pytest
from scripts import independent_identity as model


def test_measurement_decomposes_crop_shift_and_restores_the_same_photograph():
    a=np.zeros(128)
    x=a.copy()
    x[0]=.3
    y=a.copy()
    y[0]=.27
    vec=np.stack([x,y,x,y])
    report=model.record(a,vec,2.4,7)
    assert report['self']==pytest.approx(.3) and report['photo_crop']==pytest.approx(.27)
    assert report['fixed_crop']==pytest.approx(.3)
    assert report['anchor_only']==pytest.approx(.27)
    assert 'features' not in str(report)
    assert all(not isinstance(x,(list,np.ndarray)) for x in report.values())
    for bad in [vec[:3],vec[:,1:],np.full_like(vec,np.inf)]:
        with pytest.raises(ValueError):
            model.record(a,bad,0.,1)


def test_effects_are_signed_in_distance_units():
    v=model.effects(.36,dict(fixed_crop=.32,anchor_only=.39,self=.34,photo_crop=.28))
    assert v['appearance']==pytest.approx(-.045)
    assert v['alignment']==pytest.approx(.025)
    assert v['total']==pytest.approx(-.02)
    assert v['appearance']+v['alignment']==pytest.approx(v['total'])
    with pytest.raises(ValueError):
        model.effects(float('nan'),dict(fixed_crop=.1,anchor_only=.2,self=.3))


def test_summaries_require_shared_indices_not_independently_selected_medians():
    before=[dict(id=i,self=x,photo_crop=x) for i,x in enumerate([.21,.20,.39,.26,.40,.45])]
    after=[dict(id=i,self=x,photo_crop=x+.01,anchor_only=x+.01,fixed_crop=x) for i,x in
           enumerate([.10,.18,.42,.21,.21,.41]) if i in [1,2,4,5]]
    stats=model.paired(before,after,minimum=4)
    assert stats['total']['median']==pytest.approx(-.03)
    assert stats['ids']==[1,2,4,5] and stats['better']==3
    assert stats['shared_change']['median']==pytest.approx(-.02)
    for invalid in (after[:3],after+[after[0]]):
        with pytest.raises(ValueError):
            model.paired(before,invalid,minimum=4)


def test_perturbations_respect_rgb_order_and_geometry():
    image=np.zeros((70,90,3),np.uint8)
    image[20:40,32:70,0]=113
    same,_=model.warp(image,[1.,0.,0.,0.])
    assert np.array_equal(same,image)
    moved,_=model.warp(image,[1.,0.,.10,0.])
    assert moved[21,41,0]==113 and moved[21,33,0]==0
    assert not moved[:,:,1:].any()

def test_aggregation_cannot_use_duplicate_or_missing_probe_ids():
    rows=[dict(id=k,self=.11,photo_crop=.13,fixed_crop=.107,anchor_only=.101,
            anchor_shift=.0,mean_five=3.) for k in range(17)]
    assert model.summarize(rows)['n']==17
    for bad in (rows[:5],rows+[rows[0]],rows[:-1]+[dict(rows[0],id=19)]):
        with pytest.raises(ValueError):
            model.summarize(bad)


def test_release_chart_ties_crossed_measurements_to_the_independent_crop():
    from scripts.independent_report import compare
    rows=[dict(id=k,self=.11,photo_crop=.13,fixed_crop=.107,anchor_only=.101,
            anchor_shift=.0,mean_five=3.,parent=.123) for k in range(17)]
    ref=[dict(row,self=.123) for row in rows]
    summary=model.summarize(rows)
    diff=model.paired(ref,rows)
    assert compare(rows,ref,summary,diff)
    with pytest.raises(ValueError):
        compare(rows,ref,summary,dict(diff,better=20))
    changed=[dict(v,parent=.117) for v in rows]
    with pytest.raises(ValueError):
        compare(changed,ref,summary,diff)
