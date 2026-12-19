import numpy as np
import cv2 as cv
from scripts import complexion as m


def test_local_chroma_adaptation_does_not_interpret_occlusion_as_a_mark():
    rgb=np.full((140,180,3),[.545,.42,.307],'f')
    target=rgb.copy()
    target[:,78:92,:]=.018
    trust=np.ones(rgb.shape[:2],'f')
    trust[:,71:98]=0.
    shift=m.correction(target,rgb,trust,trust,.88,1.,[.67,.72,.63,.47,.18])
    np.testing.assert_allclose(shift,0.,atol=2.e-5)
    clean=m.correction(rgb*[.978,1.,1.029],rgb,trust,trust,.88,1.,[.67,.72,.63,.47,.18])
    assert np.median(clean[:,:,0])<-.009 and np.median(clean[:,:,2])>.011
    assert np.max(np.ptp(clean,axis=1))<.006


def test_regional_support_cannot_raise_prior_confidence_in_unseen_tissue():
    p=np.array([[-39.,.2,75.],[0.,-25.,104.],[75.,10.,18.],[-39.,.2,75.]])
    support=np.array([1.,1.,0.,.2])
    delta=np.ones_like(p)
    base=np.array([[.27,.18,.12]]*4)
    after=m.adapt(base,delta,np.array([0.,1.,0.,0.]),support,.23,.1)
    assert (after>=base).all()
    np.testing.assert_allclose(after[2],base[2])
    assert np.max(np.log(after/base))<.33
    assert np.max(after[-1]-base[-1])<.29*np.max(after[0]-base[0])


def test_one_off_metric_is_insufficient_for_regional_confidence():
    best=m.priority(.079,.083,4.45,4.12)
    poor=m.priority(.071,.121,3.65,6.92)
    first=m.priority(.071,.121,4.52,3.74)
    assert best<first<poor and .1<best and poor<1.43


def test_colour_slew_bound_rejects_clipped_specular_highlights():
    from scripts.complexion import specularity
    v=np.array([[[.96,.93,.91],[.71,.43,.34],[.20,.12,.069],[.99,.57,.4]]],'f')
    amount=specularity(v,v)
    assert amount.shape==(1,4)
    assert amount[0,0]<.22 and amount[0,-1]<.26 and amount[0,1]>.85 and amount[0,2]>.54


def test_block_holdout_is_disjoint_and_not_a_checkerboard_of_pixels():
    y,x=np.mgrid[:180,:250]
    held=m.holdout(x.shape,11,.142857)
    assert .118<held.mean()<.172
    assert held[:11,:11].all() or not held[:11,:11].any()
    fit=np.logical_not(m.exclusion(held,1.))
    assert not (fit&held).any() and .25<fit.mean()<.86
    assert np.sum(cv.dilate(held.astype('uint8'),np.ones((3,3),'uint8'))*fit)==0


def test_luminance_adjustment_leaves_three_channel_ratios_equal():
    data=np.ones((13,18,3),'f')*.123
    updated=m.split_color(data,1.3,.88)
    np.testing.assert_allclose(updated,.123*1.3,rtol=.00001)
    tint=np.array([[[.14,.07,-.21]]])
    np.testing.assert_allclose(m.split_color(tint,1.,.76),tint*.76,atol=1.e-7)
