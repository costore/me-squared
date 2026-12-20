import pytest
from scripts import macro_proof as proof


def test_source_consistency_and_details_for_repeat():
    data=dict(winner='x',levels={'A':.9})
    test=dict(measures={'x':dict(approved=True,score=.65,receipt=dict(levels={'A':.9},source='new'))})
    assert proof.winner(data,test,test)['source']=='new'
    test2=dict(measures={'x':dict(approved=False,score=.6,receipt=dict(levels={'A':.9},source='new'))})
    with pytest.raises(ValueError):
        proof.winner(data,test,test2)
    test2['measures']['x'].update(approved=True,receipt=dict(levels={'A':.9},source='initial'))
    with pytest.raises(ValueError):
        proof.winner(data,test,test2)
    with pytest.raises(ValueError):
        proof.winner(dict(winner=None),test,test)
