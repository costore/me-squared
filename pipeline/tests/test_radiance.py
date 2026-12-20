import numpy as np


def test_refit_ignores_outlier_catchlights_and_respects_nonnegative_gains():
    from scripts.radiance import sparse_lights
    rng=np.random.default_rng(38)
    a=rng.uniform(0,.3,(3800,3,9))
    true=np.zeros(9)
    true[[1,5,7]]=[.82,.41,.16]
    target=a@true
    target[40:80]+=1.65
    gain=sparse_lights(a,target,np.ones(3800),max_lamps=3)
    assert np.count_nonzero(gain.max(0))<=3
    assert np.min(gain)>=0
    np.testing.assert_allclose(gain.mean(0),true,atol=.018)


def test_camera_light_response_preserves_observed_asymmetric_color():
    from scripts.radiance import sparse_lights
    x=np.linspace(0,.48,600)
    a=np.stack([x,.51-x],1)
    probes=np.repeat(a[:,None,:],3,axis=1)
    color=np.array([[.8,.3],[.76,.32],[.7,.36]])
    gain=sparse_lights(probes,(probes*color).sum(2),np.ones(len(x)),max_lamps=2)
    assert gain[0,0]>gain[-1,0] and gain[0,1]<gain[-1,1]
    np.testing.assert_allclose(gain,color,atol=.03)


def test_select_illuminants_and_camera_gamma_together():
    from scripts.radiance import select_response
    from scripts.regions import srgb
    rng=np.random.default_rng(19)
    n=4000
    probes=rng.uniform(.0007,.42,(n,3,7))
    power=np.array([.76,0.,0.,.49,.19,0.,0.])
    observed=srgb(probes@power)**(1./.87)
    observed[:20]=.99
    chosen,records=select_response(probes,observed,np.ones(n),
                       dict(gamma=[.78,.87,.95,1.02],capture_exposure=0.,max_lights=3))
    assert chosen['gamma']==.87
    np.testing.assert_allclose(chosen['gains'].mean(axis=0),power,atol=.02)
    assert chosen['error']<.004 and len(records)==4
