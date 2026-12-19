import numpy as np
import pytest


def test_decomposition_modes_follow_official_model_metadata():
    from scripts.vision_tasks import traits
    assert traits('marigold-iid-appearance-v1-1')==('appearance',2)
    assert traits('marigold-iid-lighting-v1-1')==('iid',3)
    assert traits('marigold-normals-v1-1')==('normals',1)
    with pytest.raises(ValueError):
        traits('invented')


def test_roughness_separated_from_metal_and_srgb_albedo():
    from scripts.appearance_prior import split
    x=np.zeros((2,15,13,3),'f')
    x[0]=.5
    x[1,:,:,0]=.534
    x[1,:,:,1]=.16
    x[1,:,:,2]=.33
    a,r,m=split(x)
    assert np.allclose(a,.214041,atol=1.e-4) and np.allclose(r,.534) and np.allclose(m,.16)
    with pytest.raises(ValueError):
        split(np.zeros((3,14,12,3),'f'))
    x[1,1,1,0]=np.nan
    with pytest.raises(ValueError):
        split(x)


def test_calibration_on_nonoverlapping_blocks_rejects_a_flat_or_shading_only_predictor():
    from scripts.appearance_prior import holdout
    rng=np.random.default_rng(629)
    y,x=np.mgrid[:216,:246]
    truth=.54+.08*np.sin(x/13.)+.04*np.cos(y/9.)
    bad=truth*0.+.46
    good=.76*truth+.011+rng.normal(0.,.012,truth.shape)
    support=np.ones_like(truth)>.8
    for candidate in [bad,rng.uniform(.12,.48,truth.shape),.94-truth]:
        assert not holdout(candidate,truth,support,23)['compatible']
    score=holdout(good,truth,support,23)
    assert score['compatible'] and score['rank']>.81 and score['ratio']<.50
    assert score['fit_count']+score['holdout_count']==truth.size
    assert abs(score['slope']-1./.76)<.14
