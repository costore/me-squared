import numpy as np


def test_positive_fit_matches_peak_contrast_and_rejects_outliers():
    from scripts.eyelight import solve
    rng=np.random.default_rng(688)
    n=2400
    fixed=rng.uniform(.002,.012,n)
    basis=rng.uniform(.0,.02,(n,3))
    selected=np.array([1.32,.29,.52])
    y=fixed+basis@selected
    y[[30,58,111,1284,1285]]=.98
    group=np.arange(n)%4
    cfg=dict(minimum=[.55,0.,0.],maximum=[1.9,.85,1.05],prior=[1.,.38,.36],
              weight=[.04,.04,.04],iterations=40)
    amounts,record=solve(fixed,basis,y,group,cfg)
    assert np.allclose(amounts,selected,atol=.045)
    assert record['cost_after']<record['cost_before']


def test_lighting_budget_limits_extrapolation():
    from scripts.eyelight import solve
    basis=np.ones((128,1))*.041
    cfg=dict(minimum=[.32],maximum=[1.97],prior=[.67],weight=[.01],iterations=12)
    r,_=solve(np.zeros(128),basis,np.ones(128)*.2,np.zeros(128,int),cfg)
    assert 1.7<r[0]<=1.97
