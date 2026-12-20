import pytest
import numpy as np
from scripts import editorial_review as er,editorial as e


def test_cost_replay_checks_published_observations():
    source=dict(identity=.81,edge=.056,face_count=1,skin_burn=.003,near='R',cheek_range=42.,
          hair_glare=167.,contrast=78.,face_median=137.,far_blur=7.,
          parts={s:dict(median=55,spark=57,clipped=.001) for s in 'RL'},
          indices=list(range(17)),paired=[.81]*17)
    summary=dict(accepted=True,cost=e.cost(source),terms=e.terms(source))
    assert er.confirm(source,summary)
    for bad in (dict(source,hair_glare=232.),dict(source,identity=.798),
                dict(source,paired=[.81]*5),dict(source,paired=[float('nan')]*17),
                dict(source,indices=[1]*17)):
        with pytest.raises(ValueError):
            er.confirm(bad,summary)
    with pytest.raises(ValueError):
        er.confirm(source,dict(summary,cost=summary['cost']+.002))


def test_select_crops_individually_centered_in_real_image_coordinates():
    vals={'L':dict(center=[.62,.453]),'R':dict(center=[.40,.42])}
    cases=er.rects(vals,'L')
    assert cases['all']==[0.,0.,1.,1.]
    for name,key in [('near','L'),('far','R')]:
        a,b,c,d=cases[name]
        assert 0<a<c<=1 and 0<b<d<=1
        assert [(a+c)*.5,(b+d)*.5]==pytest.approx(vals[key]['center'])
        assert (c-a)*.8/(d-b)==pytest.approx(1.75)
    with pytest.raises(ValueError):
        er.rects({'L':dict(center=[.04,.0]),'R':vals['R']},'R')
