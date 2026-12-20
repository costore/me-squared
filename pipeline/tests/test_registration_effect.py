import numpy as np
import pytest
from scripts import registration_effect as reg


def test_separates_the_actual_two_changes():
    r=reg.decompose([[.90,.86],[.91,.89]])
    assert r['pixels']==pytest.approx(.02)
    assert r['alignment']==pytest.approx(-.03)
    assert r['total']==pytest.approx(-.01)
    assert reg.decompose([[.4,.3],[.4,.3]])['pixels']==0.
    assert reg.decompose([[.4,.4],[.3,.3]])['alignment']==0.
    for bad in ([.1,.2],[[1.,0.],[2.,1.]],[[np.nan,0.],[1.,1.]]):
        with pytest.raises(ValueError):
            reg.decompose(bad)


def test_paired_summary_uses_all_matched_indices():
    entries={k:dict(index=k,**reg.decompose([[.9,.86],[.91,.89]]),shared=[.842,.83],
                    landmark=[2.,2.1],anchors=.4) for k in range(4)}
    s=reg.summarize(list(entries.values()),4)
    assert s['pixels']['mean']==pytest.approx(.02)
    assert s['alignment']['median']==pytest.approx(-.03)
    assert s['shared_change']['mean']==pytest.approx(-.012)
    assert s['common']==4
    with pytest.raises(ValueError):
        reg.summarize([entries[0]]*4,4)
    with pytest.raises(ValueError):
        reg.summarize([entries[0]],4)


def test_order_independence_and_valid_closure():
    m=np.random.default_rng(1).uniform(-1,1,(40,2,2))
    for matrix in m:
        out,rev=[reg.decompose(x) for x in (matrix,matrix[::-1,::-1])]
        assert abs(out['pixels']+out['alignment']-out['total'])<1.e-14
        for k in ('pixels','alignment','total'):
            assert rev[k]==pytest.approx(-out[k])
