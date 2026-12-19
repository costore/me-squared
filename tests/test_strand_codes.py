import numpy as np
import pytest
from scipy import sparse
from scripts import strand_codes as codes


def test_coloring_with_fixed_dc_and_spatial_reuse():
    a=sparse.csr_matrix([[.2,.5,0,0],[.8,0,.4,0],[0,1.,1.,0],[0,0,0,.1]])
    x=codes.assignment(a,8)
    assert np.array_equal(x,codes.assignment(a,8))
    assert x.min()>0 and x.max()<8 and len(set(x[:3]))==3
    h=codes.modulation(x,8)
    assert h.shape==(8,4) and np.allclose(h.sum(axis=0),0)
    assert np.array_equal(h[:,:3].T@h[:,:3],np.eye(3)*8)
    for wrong in (3,5,12):
        with pytest.raises(ValueError):
            codes.assignment(a,wrong)


def test_calibrate_when_two_curves_project_to_the_same_pixel():
    a=sparse.csr_matrix([[.14,.25,0,0],[0,.3,.2,0],[0.,0,.43,.18],[0,.47,.12,.095]])
    labels=codes.assignment(a,8)
    h=codes.modulation(labels,8)
    base=np.arange(4)*.037+.24
    images=base+((h+1.)*.5@a.T)
    estimated,info=codes.recover(images,a,labels,noise=1.e-10)
    assert np.allclose(estimated.toarray(),a.toarray(),atol=.00001)
    assert info['alias_fraction']==0.
    assert np.array_equal(estimated.nonzero()[0],a.nonzero()[0])
    with pytest.raises(ValueError):
        codes.recover(images[:-1],a,labels)
    images[1,1]=np.nan
    with pytest.raises(ValueError):
        codes.recover(images,a,labels)


def test_overlapping_labels_conserve_measured_energy_in_dense_hair():
    a=sparse.csr_matrix([[.12,.24,.43],[.32,.11,.02]])
    labels=np.array([2,2,2])
    h=codes.modulation(labels,8)
    y=.11+((h+1.)*.5@a.T)
    matrix,stats=codes.recover(y,a,labels,noise=0.)
    assert stats['alias_fraction']>.5
    assert np.allclose(matrix.sum(axis=1),a.sum(axis=1))
    assert np.all(matrix.data>=0.)


def test_controlled_illumination_cannot_edit_an_unseen_guide():
    base=np.array([.005,.09,.75,.02])
    weight=np.array([1.,.32,1.,0.])
    low,high=codes.range_for(base,weight,.74)
    assert np.all((low>=0.) & (low<=base) & (base<=high) & (high<=1.))
    assert low[3]==high[3]==base[3] and high[1]<high[0]
    with pytest.raises(ValueError):
        codes.range_for(base,np.array([-1.,.2,1.,0.]),.9)


def test_psf_respects_row_boundaries_and_has_normalized_interior():
    # Four rows of width 5. The right edge cannot wrap onto the left.
    a=sparse.csc_matrix(([.2,.7],([7,4],[0,1])),shape=(20,2))
    convolved=codes.footprint_blur(a,(4,5),.56)
    assert convolved[5,1]==0.
    assert convolved[3,1]>0. and convolved[9,1]>0.
    assert 0<convolved[4,1]<.7
    assert abs(convolved[:,0].sum()-.2)<1.e-6


def test_filtered_training_loss_has_correct_derivative_without_held_leakage():
    from scripts.coded_fibres import photometric
    rng=np.random.default_rng(97135)
    mask=rng.random((7,8))
    mask[::2,::3]=0.
    image=rng.normal(0,.09,mask.shape)
    d=rng.normal(size=mask.shape)
    cost,grad=photometric(image,mask,1.54,.8,1.29,.075)
    eps=1.e-5
    value=lambda x:photometric(x,mask,1.54,.8,1.29,.075)[0]
    assert abs((value(image+eps*d)-value(image-eps*d))/(2.*eps)-(d*grad).sum())<1e-6
    assert abs(value(image+4.*(mask==0.))-cost)<1.e-11
    assert np.max(np.abs(grad[mask==0.]))==0.


def test_only_resolved_shafts_can_brighten_and_solution_is_limited():
    from scripts.coded_fibres import invert
    rng=np.random.default_rng(13)
    B=sparse.csr_matrix(np.abs(rng.normal(size=(63,3)))*.16)
    light=np.array([.04,.05,.12])
    delta=(B@[.35,-.08,.45]).reshape(7,9)
    lo=-light
    hi=np.array([.13,.38,0.])
    u,info=invert(B,delta,np.ones_like(delta),lo,hi,1.)
    assert np.all(u>=lo-1.e-8) and np.all(u<=hi+1.e-8)
    assert np.isclose(u[0],hi[0]) and u[2]==0.
    assert info['loss'][1]<info['loss'][0]
    with pytest.raises(ValueError):
        invert(B,delta,np.ones_like(delta),hi,lo,1.)


def test_ineligible_reflection_is_neither_a_white_beard_nor_observed_pigment():
    from scripts.coded_fibres import bounds
    base=np.array([.0,.047,.87,.008,.0])
    vote=np.array([.0,.01,.0,.33,1.])
    lo,hi=bounds(base,vote,np.ones(5)*.66)
    assert np.all(lo<=0.) and np.all(hi>=0.)
    assert np.all(lo*.66+base>=-1.e-8)
    assert hi[0]*.66<.063
    assert hi[2]==0.
    assert .13<hi[3]*.66<.55
    assert .61<hi[4]*.66<=.94


def test_training_replacement_is_invariant_to_the_actual_holdout_pixels():
    from scripts.coded_fibres import training_image
    rng=np.random.default_rng(101)
    observed=rng.random((41,57)).astype('f')
    valid=rng.random(observed.shape)>.24
    filled=training_image(observed,valid,1.)
    assert np.array_equal(filled[valid],observed[valid])
    assert np.allclose(filled,training_image(observed*valid,valid,1.))


def test_correct_perturbations_predict_new_combinations_better_than_zero():
    from scripts.coded_fibres import prediction
    B=sparse.csr_matrix([[.16,.11],[.035,.26],[.053,.183]])
    x=np.array([[0.,.0],[.85,.11],[.17,.93]])
    images=.17+x@B.T
    ok=prediction(B,images,x,np.ones(2),np.ones(3))
    bad=prediction(B,images,x[:,::-1],np.ones(2),np.ones(3))
    assert ok['weighted_mae']<1e-7 and ok['cosine']>.99 and ok['fractional_error']<1e-6
    assert bad['fractional_error']>.32 and bad['cosine']<ok['cosine']


def test_coded_fit_must_preserve_color_and_improve_heldout_pixels():
    from scripts.coded_fibres import verdict
    stats={'all':[.011,.0107],'held':[.010,.0094],'highlights':[.040,.037],
           'mean_bias':[.002,.001],'narrow':[.023,.0228]}
    assert verdict(stats)
    assert not verdict(dict(stats,held=[.010,.0102]))
    assert not verdict(dict(stats,highlights=[.040,.079]))
    assert not verdict(dict(stats,narrow=[.025,.027]))
    assert not verdict(dict(stats,mean_bias=[.001,.008]))


def test_material_split_accepts_a_round_tripped_scale(tmp_path):
    from scripts.coded_fibres import training_layout
    path=tmp_path/'sensor.npz'
    np.savez_compressed(path,scale=1.01)
    with np.load(path) as f:
        split=training_layout((7,12),f['scale'])
    assert np.all(split.sum(0)==5)


def test_response_bounds_preserve_the_faint_shafts_and_selected_bright_tail():
    from scripts.coded_fibres import limit_response
    prior=np.array([.8,.05,0.,.01,.96])
    trial=np.array([.1,.05,.045,.82,.97])
    v=limit_response(prior,trial,[.010,.675,.071,.63])
    assert np.all((prior-v)*(trial-v)<=1.e-9)
    assert v[1]==prior[1] and v[2]<=.010001 and .4<v[3]<.68
    assert np.allclose(v[0],.8-.675*.7)
    with pytest.raises(ValueError):
        limit_response(prior,trial,[.088,.675,.071,1.])


def test_selection_does_not_look_at_held_target():
    from scripts.coded_fibres import select_tone
    def row(train,held,bias):
        return dict(train=train,held=held,bias=bias,highlights=.02)
    choices=[row(.05,.053,.003),row(.042,.049,.004),row(.035,.03,.022),row(.039,.048,.005)]
    assert select_tone(choices)==3
    choices[3]['held']=.3
    assert select_tone(choices)==3
    assert select_tone(choices[:1])==0


def test_round_records_codes_between_mount_and_publication():
    from scripts.pipeline import plan
    steps={row.label:row for row in plan()}
    assert list(steps).index('mount')<list(steps).index('codes')<list(steps).index('studio')
    assert {'strand_codes.py','probe_codes.py','coded_fibres.py','strand-codes.json','pale-response.json'}<={p.name for p in steps['codes'].files}
