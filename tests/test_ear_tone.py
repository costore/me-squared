import numpy as np
from scripts.ear_tone import weight, basis, calibrate, vascular, apply_maps


def test_ear_region_does_not_include_a_cheek_or_chin():
    sites=np.array([[-79.,19.,-9.],[67.,24.,59.],[43.,-63.,53.],[0.,0.,95.]])
    m=weight(sites)
    assert m[0]>.91 and not np.any(m[1:])


def test_tissue_retains_handedness_and_a_local_occlusion_cannot_dominate_the_colour():
    rng=np.random.default_rng(125)
    sites=np.array([79.,20.,1.])+rng.normal(size=(800,3))*[1.5,4.,5.]
    M=basis(sites)
    assert np.allclose(M.sum(1),1.)
    a=np.ones((800,3))*.4
    b=a*[.89,.81,.93]
    b[:55]=.07
    params,_=calibrate(a,b,M,np.ones(len(a)))
    predicted=np.exp((M@params)*.46)
    assert np.median(predicted[:,1])<np.median(predicted[:,0])<np.median(predicted[:,2])
    assert .78<np.median(predicted)<.95


def test_vascular_band_is_continuous_independent_of_loop_order():
    sites=np.random.default_rng(34).uniform([74.,-7.,-8.],[83.,33.,11.],(725,3)).astype('f')
    signal=vascular(sites)
    assert np.array_equal(signal,vascular(sites[::-1])[::-1])
    assert .0005<np.std(signal)<.28
    assert np.max(abs(signal-vascular(sites+[1.e-5,0.,0.])))<.0005


def test_zero_confidence_leaves_unrelated_parts_of_all_maps_identical():
    p=np.array([[36.,12.,83.],[83.,13.,1.]])
    maps=dict(albedo=np.full((2,3),.45),roughness=np.full(2,.4),subsurface=np.full(2,.31),specular=np.full(2,.3))
    delta=np.full((2,3),-.04)
    output=apply_maps(p,maps,delta)
    for key in maps:
        assert np.array_equal(output[key][0],maps[key][0])
        assert np.isfinite(output[key]).all() and not np.allclose(output[key][1],maps[key][1])
