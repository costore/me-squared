"""The macro response of imported surface samples never excuses drift in a real photograph."""
import pytest
from scripts import relief_guard as g


def records():

    def row(value,rms):
        return dict(distance=value,delta=.0001,qualified=True),dict(rms=rms)
    data,stats=zip(row(.140,.074),row(.053,.083),row(.039,.09),row(.024,.065))
    base=dict(residual=.021,prior_error=.019,contrast=.99,drift=-.005)
    photo=[[base,base],[base,base],[base,dict(base,residual=.023)],[base,base]]
    return data,dict(statistics=stats,prior=dict(rms=.095)),photo


def test_reject_a_better_macro_if_the_other_cheek_loses_registered_features():
    data,field,photo=records()
    assert g.select(data,field,photo)==1
    photo[1][0]=dict(photo[1][0],contrast=.83)
    assert g.select(data,field,photo) is None


def test_require_independent_evidence_for_each_mixture():
    data,field,photo=records()
    with pytest.raises(ValueError):
        g.select(data,field,photo[:-1])
    with pytest.raises(ValueError):
        g.select(data[:-1],field,photo)


def test_do_not_keep_any_mold_on_a_branch_with_a_passed_relief():
    assert g.already(dict(material=dict(epidermis=dict(detail=dict(molds=True)))))
    assert not g.already(dict(material={}))
