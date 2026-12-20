import cv2 as cv
import numpy as np
import pytest
from scripts import skin_phase as s


def patch():
    y,x=np.indices((156,242),'f')
    source=np.random.default_rng(41).normal(0,.052,x.shape).astype('f')
    fine=cv.GaussianBlur(source,(0,0),.59)
    light=0.13*np.sin(x/85.)+.013*np.cos(y/27.)
    truth=(light+fine).astype('f')
    shade=(.14*np.cos(x/124)+.012*np.sin(y/23)).astype('f')
    tint=cv.remap(truth,x+.2,y-.38,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
    rendered=tint*1.2+shade
    target=truth*1.2+shade
    return tint,rendered,target


def test_local_complex_transfer_restores_displaced_texture_without_relighting():
    tex,base,true=patch()
    delta,stats=s.inverse(tex,base,true,1.)
    corrected=base+1.2*delta
    assert np.mean(abs((true-corrected)[13:-13,13:-13]))<np.mean(abs((true-base)[13:-13,13:-13]))*.62
    assert np.max(abs(delta))<=s.OPT['max_log']+.000001
    assert np.std(cv.GaussianBlur(delta,(0,0),6.))<.00044
    assert stats['tiles']>7
    np.testing.assert_allclose(s.inverse(tex,base,base,1.)[0],0.,atol=1.e-7)


def test_photometric_only_error_and_input_mismatch():
    tex,base,true=patch()
    y,x=np.indices(tex.shape,'f')
    delta,_=s.inverse(tex,base,base+.052*np.cos(x/66.)-.093,1.)
    assert np.std(delta)<.00003
    with pytest.raises(ValueError):
        s.inverse(tex,base[:20],true,1.)
    with pytest.raises(ValueError):
        s.inverse(tex,base,true,-1.)


def test_phase_measure_tracks_position_separately_from_energy():
    tex,base,true=patch()
    a=s.measure(true,true,base,np.ones_like(tex),1.)
    b=s.measure(true,true,true,np.ones_like(tex),1.)
    assert a['bands'][0]['corr']<.96
    assert all(abs(item['corr']-1.)<1.e-5 for item in b['bands'])
    assert a['residual']>b['residual']+.0008
    assert a['spectral']>b['spectral']
    assert s.better(a,b)
    assert not s.better(b,a)
    assert not s.better(a,dict(b,contrast=0.))


def test_pigment_step_preserves_saturation_reflectance_and_unknown_texels():
    tex,base,true=patch()
    rgb=np.stack([tex+.41,tex+.31,tex+.21],-1)
    delta=np.clip(true-base,-.053,.053)
    delta[:29]=0.
    out=s.repaint(rgb,delta,1.22)
    np.testing.assert_array_equal(out[:29],rgb[:29])
    np.testing.assert_allclose(out[:,:,0]/out[:,:,1],rgb[:,:,0]/rgb[:,:,1],atol=6.e-7)
    assert np.max(abs(np.log(out/rgb)))<=s.OPT['max_log']+1.e-6
    with pytest.raises(ValueError):
        s.repaint(rgb[1:],delta,1.)
    with pytest.raises(ValueError):
        s.repaint(rgb,delta,np.inf)


def test_trust_is_continuous_and_protects_support_edge_and_occluders():
    valid=np.ones((225,204),'f')
    valid[93:144,80:120]=0.
    valid[:10]=0.
    w=s.confidence(valid,1.)
    assert np.all(w[valid==0]==0.)
    assert np.max(w)>.99
    assert np.max(abs(np.diff(w,axis=0)))<.066
    assert w[0].sum()==w[-1].sum()==0.


def test_4k_proof_expands_native_border_outward_without_camera_shift():
    from scripts.pigment_delta import resized
    box=[423,413,819,560]
    a=resized(box,[1280,1707],[3071,4096])
    result=np.asarray(a)*np.tile([1280/3071,1707/4096],2)
    assert np.all(result[:2]<=box[:2]) and np.all(result[2:]>=box[2:])
    assert np.max(abs(result-box))<.5
    with pytest.raises(ValueError):
        resized(box,[1280,1707],[1764,4096])


def test_confirmation_rejects_increased_unobservable_energy_and_selection_uses_only_first_mask():
    tex,base,true=patch()
    w=np.ones_like(tex)
    a=s.measure(true,true,base,w,1.)
    b=s.measure(true,true,true,w,1.)
    rows=[dict(search=a,second=b),dict(search=b,second=a)]
    assert s.select(rows)==1
    assert s.confirm(a,b,[.011,.0113])
    assert not s.confirm(a,b,[.011,.0189])
    assert not s.confirm(b,a,[.011,.009])


def test_fine_detail_compensation_preserves_dc_and_uses_no_synthetic_grain():
    tex,base,true=patch()
    constant=np.ones_like(tex)*.27
    np.testing.assert_allclose(s.compensate(constant,1.),constant,atol=1.e-6)
    np.testing.assert_allclose(s.compensate(true,1.,{}),true,atol=1.e-6)
    boosted=s.compensate(true,1.)
    assert .0005<np.std(boosted-true)<.012
    assert abs(np.mean(boosted-true))<.000051
    assert np.corrcoef((boosted-true).ravel(),(true-cv.GaussianBlur(true,(0,0),.9)).ravel())[0,1]>.97
