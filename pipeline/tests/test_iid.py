import numpy as np


def test_light_scale_estimation_ignores_eyeglass_reflections():
    from scripts.intrinsic_light import calibrate
    rng=np.random.default_rng(613)
    a=rng.uniform(.14,.27,(120,142,3))
    s=rng.uniform(.13,.64,(120,142,3))
    r=rng.uniform(.001,.06,(120,142,3))**1.1
    support=np.ones(a.shape[:2])
    diffuse=np.array([1.6,1.8,1.55])
    glossy=np.array([.47,.68,.395])
    observed=a*s*diffuse+r*glossy
    observed[:4]=.83
    observed[52:70]=.082
    support[52:70]=0.
    d,k,score=calibrate(a,s,r,observed,support)
    np.testing.assert_allclose(d,diffuse,atol=.006)
    np.testing.assert_allclose(k,glossy,atol=.014)
    assert score['median_abs']<.004 and score['inlier_fraction']>.85


def test_non_finite_or_flat_estimates_are_rejected():
    from scripts.intrinsic_light import calibrate
    import pytest
    plane=np.full((48,56,3),.5)
    for field in (plane,np.full_like(plane,np.nan)):
        with pytest.raises(ValueError):
            calibrate(field,plane,plane,plane,plane[:,:,0])


def test_residual_estimates_do_not_replace_measured_features():
    from scripts.intrinsic_light import low_band
    y,x=np.mgrid[:210,:300]
    low=np.sin(x/42.)*.25
    full=low+np.sin(x*.84)*.12
    trust=np.ones_like(low)
    trust[60:110]=0.
    full[60:110]=-2.
    smooth=low_band(full,trust,6.)
    assert np.median(abs(smooth[120:,15:-15]-low[120:,15:-15]))<.008
    assert np.abs(smooth[84]).max()<.025


def test_known_miopen_failure_safely_routes_only_intrinsic_models_to_cpu():
    from scripts.intrinsic_light import backends
    spec=dict(device='auto',cpu_only_arches=['gfx1151'])
    assert backends(spec,'HIP',['amdgcn-amd-amdhsa--gfx1151'])==['cpu']
    assert backends(spec,'HIP',['gfx1100'])==['auto','cpu']
    assert backends(spec,'CPU',['gfx1100'])==['cpu']
    assert backends(dict(spec,device='CPU'),'HIP',[])==['cpu']
