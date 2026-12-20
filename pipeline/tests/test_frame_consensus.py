import pytest
from scripts import frame_consensus as m


def measurement(drop,eye=1.):
    base=dict(error=20.,edge=11.,shadow=18.,streak=44.,wider=4.1)
    row=dict(band={k:v*(1.-drop) if k!='wider' else v for k,v in base.items()},
             left=.084*eye,right=.086*eye,eyes=6.4*eye,colour=.040*eye,details=.009*eye)
    return dict(fit=row,held=row.copy())


def test_consensus_rejects_large_gain_on_one_seed_only():
    a=measurement(0.)
    first=[a,measurement(.20),measurement(.10),measurement(.12)]
    second=[a,measurement(.05,1.12),measurement(.11),measurement(.03)]
    assert m.consensus(first,second)==2
    first[2]['held']['eyes']=8.4
    assert m.consensus(first,second)==2
    assert not m.both(first,second,2)
    with pytest.raises(ValueError):
        m.consensus(first,second[:-1])


def test_flat_response_stops():
    a=measurement(0.)
    table=[a,measurement(.0012),measurement(.002),measurement(.08,1.08)]
    assert m.consensus(table,table)==0
    assert not m.both(table,table,0)
