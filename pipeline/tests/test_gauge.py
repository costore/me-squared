import numpy as np


def test_retain_sparse_guards_and_fixed_highlights():
    from scripts.gauge import redistribute
    count=900
    r=np.tile(np.linspace(.033,.005,11),(count,1))
    score=np.tile(np.arange(100)/100.,9)
    a=np.full(count,.5)
    a[:100]=1.0
    silver=np.zeros(count)
    silver[100:120]=.89
    rng=np.random.default_rng(21242)
    keep,revised=redistribute(r,a,score,silver,rng,1.23,.064)
    assert keep[:120].all() and keep[120:].mean()<.52
    assert score[keep].mean()>score[~keep].mean()
    np.testing.assert_allclose(revised[:100],r[:100])
    assert .38<revised[keep & (np.arange(count)>=120),0].sum()/r[120:,0].sum()<.64


def test_normalized_density_decreases_locally_at_high_coverage_only():
    from scripts.gauge import relative
    y,x=np.mgrid[:115,:98]
    measured=(x<54)*.38
    goal=(x<54)*.13
    ratio=relative(measured.astype('f'),goal.astype('f'),np.ones_like(measured),1.,.41,.8)
    assert .4<=ratio[48,27]<.66 and ratio[52,96]>.96
