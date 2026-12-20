from scripts import fibre_proofs as f
import pytest


def test_both_actual_exposures_refer_to_same_model():
    a={'approved':True}
    first=dict(accepted=['A','B'],frames={'A':dict(asset=dict(sha='before'))},summary={'A':{'tests':a}})
    confirm=dict(accepted=['A'],frames={'A':dict(asset=dict(sha='before'))},summary={'A':{'tests':a}})
    assert f.entry('A',first,confirm)=='before'
    with pytest.raises(ValueError):
        f.entry('B',first,confirm)
    confirm['frames']['A']['asset']['sha']='changed'
    with pytest.raises(ValueError):
        f.entry('A',first,confirm)


def test_merge_approvals_only_if_all_views_pass():
    assert f.merge(dict(crop=True,whole=True,optic=True))
    assert not f.merge(dict(crop=True,whole=False,optic=True))
    assert not f.merge(dict(crop=True,whole=True,optic=None))
    with pytest.raises(ValueError):
        f.merge({})
