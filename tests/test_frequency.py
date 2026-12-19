import numpy as np
import pytest
from scripts.frequency import projection, footprint, controls, stats, delta, choose, OPT


def test_crop_coordinates_track_full_camera_pixels_exactly_even_when_jpeg_is_portrait():
    shape=[1280,1707]
    rect=[501,412,721,567]
    w,h,box=projection(shape,rect,3)
    assert (w,h)==(3840,5121)
    assert box==[1503,1236,2163,1701]
    with pytest.raises(ValueError):
        projection(shape,[88,-3,1100,340],2)


def test_adaptive_reference_finds_an_unobstructed_nearby_skin_window():
    valid=np.ones((220,246),bool)
    valid[58:126,93:180]=False
    a,b,c,d=footprint(valid,[118,67],[108,55])
    assert c-a==108 and d-b==55
    assert valid[b:d,a:c].all()
    with pytest.raises(ValueError):
        footprint(valid & False,[0,0],[52,40])


def test_spectrum_discriminates_washboard_pattern_and_protects_visible_structure():
    y,x=np.indices((185,212))
    rng=np.random.default_rng(33)
    signal=.6+.05*np.sin(.132*y)+rng.normal(0,.023,x.shape)
    bias=signal+.066*np.cos(x*2.6)
    sharp=stats(signal)
    bad=stats(bias)
    assert max(bad['power'])>max(sharp['power'])
    controls=delta(sharp,sharp)
    assert controls['loss']<1.e-8
    assert delta(sharp,bad)['loss']>.12
    assert delta(sharp,stats(signal+.08))['mid']>.05


def test_ablation_is_never_a_candidate_and_macro_gain_has_to_hold_on_both_crops():
    assert all(c.get('diagnostic') for c in controls(OPT) if min(c.get('micro',1),c.get('pigment',1),c.get('pore',1))==0)
    def row(loss,held,diagnostic=False,mid=.01):
        return dict(loss=loss,held=held,control=dict(diagnostic=diagnostic),mid=mid)
    table=[row(.2,.24),row(.06,.13,True),row(.15,.35),row(.18,.21),row(.06,.08,False,.041)]
    assert choose(table,OPT)==3
    assert choose(table[:3],OPT)==0


def test_proposal_must_reproduce_only_a_projectable_condition():
    from scripts.frequency import material_change
    base=dict(micro=.83,pores=dict(strength=.5,fine_noise=.38,spacing_mm=.4))
    proposed=material_change(base,dict(diagnostic=False,micro=.5,pore=.8,frequency=1.12,grain=1.1))
    assert proposed['micro']==pytest.approx(.415)
    assert proposed['pores']['strength']==pytest.approx(.4)
    assert proposed['pores']['fine_noise']==pytest.approx(.418)
    assert proposed['pores']['spacing_mm']==pytest.approx(.4/1.12)
    assert base['pores']['strength']==.5
    with pytest.raises(ValueError):
        material_change(base,dict(diagnostic=True,pigment=0.))
    with pytest.raises(ValueError):
        material_change(base,dict(diagnostic=False,unimplemented=1.2))


def test_spectral_sweep_is_a_gated_stage():
    from scripts.pipeline import feedback_stages
    stages={s.label:s for s in feedback_stages()}
    assert list(stages).index('deblocked')<list(stages).index('spectrum')
    assert {'probe_frequency.py','frequency.py','frequency.json'}<={p.name for p in stages['spectrum'].files}
    assert '29_spectrum' in [p.name for p in stages['spectrum'].managed()]
