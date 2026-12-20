"""Piecewise choices on a closed loop, with no access to the held measurements."""
import itertools
import numpy as np
import pytest
from scripts import curve_fit as c


def test_exact_cycle_matches_enumeration_including_last_edge():
    rng=np.random.default_rng(78)
    unary=rng.uniform(size=(6,4))
    trans=rng.uniform(size=(4,4))
    trans*=1-np.eye(4)
    out=c.closed(unary,trans)
    def cost(row):
        return sum(unary[i,j]+trans[row[i-1],j] for i,j in enumerate(row))
    oracle=min(itertools.product(range(4),repeat=6),key=cost)
    assert np.array_equal(out,oracle)
    assert np.array_equal(np.roll(out,2),c.closed(np.roll(unary,2,axis=0),trans))
    with pytest.raises(ValueError):
        c.closed(unary,trans[:3])


def test_fit_ignores_reserved_sectors_and_has_finite_curvature():
    n=160
    signals=np.array([[0.,0.,0.],[.18,.14,-.05],[-.18,.14,.06]])
    losses=np.full((n,3),.17)
    losses[:,0]=.125
    losses[47:89,2]=.067
    reserve=np.arange(n)//3%5==2
    trust=np.ones(n)
    ref=c.optimize(losses,trust,reserve,signals,.045,.003,2.8)
    losses[reserve]=[0.,.8,.1]
    trust[reserve]=94.
    got=c.optimize(losses,trust,reserve,signals,.045,.003,2.8)
    np.testing.assert_allclose(got,ref)
    assert np.linalg.norm(got[0])<1.e-4 and got[65,0]<-.15
    assert np.abs(got-np.roll(got,1,axis=0)).max()<.039
    assert np.allclose(c.optimize(np.full_like(losses,.08),trust,reserve,signals,.045,.003,2.8),0.)


def test_local_likelihood_agrees_with_independent_wire_metric():
    from scripts import wire_profile as w
    rng=np.random.default_rng(247)
    n=160
    truth=w.describe(rng.uniform(.09,.74,size=(n,81)))
    y=rng.uniform(.08,.79,size=(n,81))
    weight=w.weights(truth)
    held=np.arange(n)%5==0
    scores=c.cost(truth,y)
    expected=w.score(truth,w.describe(y),weight,held)
    for k,m in [('fit',~held),('held',held)]:
        assert float(np.average(scores[m],weights=weight[m]))==pytest.approx(expected[k]['score'])
