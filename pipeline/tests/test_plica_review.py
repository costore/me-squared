import pytest
from scripts import plica_review as r


def test_second_pair_preserves_registered_cases():
    a={'accepted':['reed','lace','edge','veil']}
    b={'accepted':[],'comparisons':{'reed':{},'lace':{}}}
    assert r.reserve(a,b)==['edge','veil']
    assert not r.reserve(a,dict(b,accepted=['lace']))
    with pytest.raises(ValueError):
        r.reserve(a,dict(b,comparisons={'reed':{},'unknown':{}}))
