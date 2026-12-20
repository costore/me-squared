import pytest
from scripts import folio_review as r


def test_publication_checks_ignore_identity_upswing_if_other_signals_degrade():
    a=dict(identity=.91,shared=.89,points=2.4,skin=3.,loss=.11,balanced=.072,mask=.967,
           nose=4.0,eyes=6.1,lips=2.2,median=2.65,repeat=.902)
    assert r.review(a,a)['qualified']
    for k,v in [('skin',3.56),('loss',.125),('points',3.1),('shared',.875),('mask',.91),('nose',5.),
                ('eyes',7.1),('lips',2.57),('balanced',.092),('repeat',.89),('median',2.93)]:
        change=r.review(a,dict(a,identity=.928,**{k:v}))
        assert not change['qualified'],k
    with pytest.raises(ValueError):
        r.review(a,dict(a,points=float('inf')))
