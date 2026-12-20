"""Predict and measure local attenuation without tuning against withheld pixels."""
import numpy as np
from scipy.sparse import csc_matrix
import pytest
from scripts import brow_inverse as b


def test_sector_calibration_estimates_signed_optical_response():
    rng=np.random.default_rng(16)
    trials=rng.uniform(-.4,.6,(7,18))
    basis=csc_matrix(rng.uniform(0.,.12,(960,len(trials[0]))))
    changes=(-(basis@trials.T)*.18).T.reshape(7,24,40)
    response=b.attenuation(basis,trials,changes,1.6,.000001)
    z=(response@trials.T).T.reshape(7,24,40)
    assert np.mean(abs(z-changes))<.00001
    assert np.all(response.data<=0.)
    assert b.attenuation(basis,trials,-changes,1.6,.00001).nnz==0
    with pytest.raises(ValueError):
        b.attenuation(basis,trials[:-1],changes,1.6,.00001)


def test_photometric_and_directional_derivative_uses_observations_only():
    rng=np.random.default_rng(19)
    w=(rng.random((54,73))>.22).astype('d')
    ref=rng.normal(.41,.05,w.shape)
    img=rng.normal(.39,.044,w.shape)
    v=rng.normal(0.,.1,w.shape)
    energy=b.mismatch(ref,w,1.,1.7,2.4)
    diff,grad=energy(img)
    h=2.e-6
    assert np.isfinite(diff) and diff>0.
    assert np.sum(v*grad)==pytest.approx((energy(img+h*v)[0]-energy(img-h*v)[0])/(2*h),rel=2.e-6)
    assert not (grad[w==0.]!=0.).any()
    ref[w==0.]=.98
    img[w==0.]=.0
    result=b.mismatch(ref,w,1.,1.7,2.4)(img)
    assert result[0]==pytest.approx(diff,abs=1.e-10) and np.allclose(grad,result[1],atol=1.e-11)


def test_holdout_block_and_nonpositive_sensitivities_have_no_effect():
    rng=np.random.default_rng(31)
    w=np.ones((39,42))
    w[:,22:]=0.
    M=np.zeros((*w.shape,5))
    for i in range(5):
        M[7:28,2+i*7,i]=-.096
    img=rng.normal(.4,.06,w.shape)
    target=img+M@np.array([.34,-.24,.19,.26,-.47])
    basis=csc_matrix(M.reshape(-1,5))
    x,fit=b.solve(basis,img,target,w,1.,np.full(5,.035),[1.,.7,.13,.04])
    assert np.allclose(x[-2:],0.) and np.allclose(x[:3],[.34,-.24,.19],atol=.055)
    assert fit['after']<fit['before']
