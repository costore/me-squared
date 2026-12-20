import numpy as np
import cv2 as cv
import pytest
from scripts import response_field as m


def images():
    y,x=np.indices((148,194),'f')
    z=np.random.default_rng(58).normal(0.,.038,x.shape).astype('f')
    t=np.random.default_rng(17).normal(0.,.021,x.shape).astype('f')
    def forward(q):
        return cv.GaussianBlur(q,(0,0),.53)*(.92+.25*x/x.shape[1])
    luma=.62+.09*np.cos(x*.04)-.037*np.sin(y*.062)
    return z,t,luma,forward


def test_measured_signed_illumination_difference_and_reciprocity():
    a,t,light,render=images()
    u=render(a)
    result=m.derivative(light,light*np.exp(u),light*np.exp(-u),np.ones_like(light))
    np.testing.assert_allclose(result[0],u,atol=2.e-6)
    assert result[1]['bias_rms']<1.e-6
    with pytest.raises(ValueError):
        m.derivative(light,light*np.exp(u),light*np.exp(u),np.ones_like(light))
    with pytest.raises(ValueError):
        m.derivative(light,light,light,np.zeros_like(light))


def test_transfer_uses_known_signal_and_does_not_apply_lighting_or_make_up_texture():
    a,t,light,render=images()
    step,metrics=m.recover(a,render(a),render(t),np.ones_like(a),1.)
    assert metrics['used']>10
    useful=np.s_[14:-14,14:-14]
    high=lambda q:(q-cv.GaussianBlur(q,(0,0),1.6))[useful]
    assert np.std(high(render(t)-render(step)))<np.std(high(render(t)))*.69
    assert np.max(abs(step))<=m.OPT['limit']+1.e-7
    assert np.std(m.recover(a,render(a),light,np.ones_like(a),1.)[0])<.00009
    assert np.max(abs(m.recover(a,render(a),t*0.,np.ones_like(a),1.)[0]))==0.
    with pytest.raises(m.Unavailable):
        m.recover(a,render(a),render(t),a*0.,1.)


def test_exclude_unreliable_fibres_hard_edges_and_protect_moles():
    _,_,rgb,_=images()
    mask=np.ones_like(rgb)
    dark=rgb.copy()
    dark[80:85,120:126]=.16
    hair=mask.copy()
    hair[34,101]=.31
    validity=m.visibility(mask,mask*0.,hair,dark,1.)
    assert validity[34,101]==0.
    assert validity[82,123]==0.
    assert validity[62,43]>.99
    mask[:,20:30]=0.
    assert m.visibility(mask,mask*0.,hair,rgb,1.)[71,23]==0.


def test_multi_zone_selection_respects_individual_rollbacks_and_independent_scoring():
    import copy
    row=dict(residual=.031,prior_error=.027,drift=.002,spectral=.22,
             contrast=1.14,bands=[dict(corr=.42)])
    improved=dict(row,residual=.024,prior_error=.02,contrast=.945,spectral=.07,bands=[dict(corr=.67)])
    other=dict(row,residual=.023,prior_error=.019,contrast=.935,spectral=.058,bands=[dict(corr=.73)])
    def expose(*regions):
        return [dict(search=x,second=copy.deepcopy(x)) for x in regions]
    data=[expose(row,row,row),expose(improved,row,other),expose(other,row,improved)]
    assert m.select(data)==[2,0,1]
    data[2][0]['second']['drift']+=.002
    assert m.select(data)==[0,0,1]
    assert not m.improvement(row,dict(other,contrast=.44))
    assert not m.improvement(row,dict(other,spectral=.36))
    assert not m.improvement(row,dict(other,bands=[dict(corr=.31)]))


def test_patch_inversion_does_not_edit_unselected_regions():
    layers=np.zeros((24,81,3),'f')
    for i in range(3):
        layers[:,i*27:i*27+22,i]=.9
    alpha=m.spatial_gain(layers,[1,0,3])
    assert not np.any(alpha[:,27:54])
    assert np.max(alpha[:,54:])>np.max(alpha[:,:27])>0.
    with pytest.raises(ValueError):
        m.spatial_gain(layers,[1,-1,3])
    with pytest.raises(ValueError):
        m.spatial_gain(layers,[1,1])


def test_full_gate_checks_correct_sensor_and_independent_detail():
    a,t,light,render=images()
    ctx=dict(truth=light,goal=light,px=1.,area=light*0.+1.,
             zone=np.stack([np.ones_like(t)]*3,axis=2),box=[0,0,194,148])
    signal=cv.resize(np.exp(.09*light-1.),(388,296))
    rgb=np.dstack([signal]*3)
    stats=m.resolution(ctx,rgb,[0,0,194,148],[194,148],[[10,30,100,112]]*3)
    assert len(stats)==3 and stats[2]['extra']>0
    with pytest.raises(ValueError):
        m.resolution(ctx,rgb[:17],[0,0,194,148],[194,148],[[10,30,100,112]]*3)
    b=dict(residual=.031,prior_error=.026,drift=.002,spectral=.17,contrast=1.07,
           extra=.021,bands=[dict(corr=.4)])
    c=dict(b,residual=.021,prior_error=.019,spectral=.12,contrast=.96,
           extra=.019,bands=[dict(corr=.67)])
    assert m.at_scale(b,c)
    assert not m.at_scale(b,dict(c,extra=.001))
    assert not m.at_scale(b,dict(c,extra=.041))
