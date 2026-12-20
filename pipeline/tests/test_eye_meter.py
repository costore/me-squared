"""A measured fill must retain the camera, target and optical model."""
from copy import deepcopy
import numpy as np
import pytest


def subject():
    lights={k:[[.6,.1,.1],.5,i+1.,[1.,.98,.97]] for i,k in enumerate(('Softbox','Bounce','Strip','Kicker'))}
    return dict(name='fixed',environment=.082,lights=lights,exposure=0.,look='AgX - High Contrast',
        companion=dict(location=[-.09,-.73,-.35],size=[.106,.067],color=[1.,1.,1.],power=.62),
        eyelight=dict(location=[-.01,-.74,.11],size=[.093,.053],color=[.98,1.,1.],power=.53))


def test_sampling_is_additive_and_fitted_profile_matches_requested_probe_weights():
    from scripts import eye_meter as e
    original=subject()
    backup=deepcopy(original)
    spec=e.settings(original,'eye','x')
    panel=spec['panels']
    assert panel[0]['location']==backup['companion']['location'] and len(panel)>2
    assert len(spec['sources'])==7+len(panel)
    assert len(set(spec['sources'].values()))==len(spec['sources'])
    val=np.array([.81,.96,1.,1.07,1.6,.88,1.13])
    for i,low in enumerate(panel):
        profile=e.develop(spec,val,i,0,'evaluation')
        assert profile['companion']['location']==low['location']
        assert profile['companion']['power']==pytest.approx(low['power']*val[5])
        assert profile['environment']==pytest.approx(original['environment']*val[6])
        assert profile['lights']['Softbox'][2]==pytest.approx(.81)
        assert profile['eyelight']['power']==pytest.approx(.53*val[4])
        assert original==backup
    assert original==spec['anchor']


def test_forbid_unknown_pose_tampered_reading_or_negative_light():
    from scripts import eye_meter as e
    with pytest.raises(ValueError):
        e.settings(subject(),'xx','scene')
    spec=e.settings(subject(),'front','scene')
    for bad in [[1.]*6,[0.]*7,[-1.]*7,[float('nan')]*7]:
        with pytest.raises(ValueError):
            e.develop(spec,np.array(bad),0,0,'invalid')
    with pytest.raises(ValueError):
        e.develop(spec,np.ones(7),len(spec['panels']),0,'missing')


def test_meter_uses_one_lower_panel_and_preserves_fixed_paths_and_ambient():
    from scripts import eye_meter as e
    spec=e.settings(subject(),'front','x')
    gain=np.array([1.,.5,.98,1.12,.76,1.4,1.1])
    matrix=e.intensities(spec,[(gain,2),(np.ones(7),1)])
    assert matrix.shape==(2,len(spec['sources']))
    a,b=[dict(zip(spec['sources'],x)) for x in matrix]
    assert a['Fixed']==b['Fixed']==1.
    assert a['Ambient']==pytest.approx(1.1)
    assert a['Lower02']==pytest.approx(1.4/spec['gain'])
    assert a['Lower01']==a['Lower00']==b['Lower02']==0
    assert a['Bounce']==.5


def test_packed_spectral_response_agrees_with_dense_display():
    from scripts import eye_meter as e
    from scripts.portrait_meter import display
    rng=np.random.default_rng(125)
    fields=rng.uniform(0,.9,(42,3,12)).astype('f')
    matrix=rng.normal(.9,.4,(7,12))
    cube=rng.random((26,26,26,3))
    color=np.array([.27,.64,.09])
    actual=e.readout(fields,matrix,cube)
    expected=display(np.einsum('nck,pk->pnc',fields,matrix),cube)@color
    np.testing.assert_allclose(actual,expected,atol=1.e-5)
    with pytest.raises(ValueError):
        e.readout(fields,matrix[:,:8],cube)


def test_bounded_design_is_repeatable_and_has_a_reference_arm():
    from scripts import eye_meter as e
    a=e.design(4,32,113)
    assert np.array_equal(a,e.design(4,32,113))
    assert a.shape==(32,7) and np.allclose(a[0],1.)
    assert (a>=np.array(e.OPT['bounds'])[:,0]).all()
    assert (a<=np.array(e.OPT['bounds'])[:,1]).all()
    assert not np.array_equal(a,e.design(3,32,113))


def test_readings_reward_a_visible_dark_iris_and_local_contrast_without_clipping():
    from scripts import eye_meter as e
    x=np.linspace(.007,.09,420)
    x[-4:]=.61
    score=e.detail_cost(np.stack([x,x*.14,np.maximum(x,.2),np.minimum(x*2.,1.)]))
    assert len(score)==4 and np.argmin(score)==0
    assert score[0]<score[-1]
    ref=np.linspace(.184,.813,420)
    same=e.tone_cost(np.stack([ref,ref*.4,1.-ref,np.ones_like(ref)]),ref)
    assert same.min()==pytest.approx(0,abs=1.e-5)
    assert np.argmin(same)==0
    assert same[2]>same[0]


def test_first_pass_uses_identical_spectral_probes_and_separate_regions():
    from scripts import eye_meter as e
    from scripts.portrait_meter import nodes
    spec=e.settings(subject(),'eye','x')
    random=np.random.default_rng(543)
    field=random.random((96,3,len(spec['sources']))).astype('f')*.036
    masks={'skin':(slice(0,32),random.uniform(.4,.9,32),1.),
           'eyes':(slice(32,63),random.uniform(.01,.19,31),.4)}
    buf=dict(groups=field,regions=masks,iris=slice(63,96))
    cube=np.clip(np.stack(np.meshgrid(nodes(11),nodes(11),nodes(11),indexing='ij'),-1),0,1)
    trials=[(d,1) for d in e.design(0,8,111)]
    rank=e.estimate(spec,buf,cube,trials)
    assert rank.shape==(8,) and np.all(np.isfinite(rank)) and np.ptp(rank)>0.
    np.testing.assert_allclose(rank[::-1],e.estimate(spec,buf,cube,trials[::-1]),atol=2.e-6)
    with pytest.raises(ValueError):
        e.estimate(spec,dict(buf,regions={}),cube,trials)


def test_face_forward_model_preserves_ocio_colour():
    from scripts import eye_meter as e
    from scripts.portrait_meter import display
    rng=np.random.default_rng(721)
    groups=rng.random((33,23,3,9),dtype='f')*.5
    weights=rng.random(9)
    cube=rng.random((11,11,11,3))
    expected=display(np.einsum('ijck,k->ijc',groups,weights),cube)
    result=e.forecast(groups,weights,cube)
    np.testing.assert_allclose(result,expected,atol=1.e-5)


def test_forecast_choice_spreads_proposals_across_lights_and_holds_identity():
    from scripts import eye_meter as e
    def row(panel,look,score,identity,dark=.09):
        return dict(panel=panel,look=look,total=score,alignment=identity,aperture=dict(near_black=dark))
    anchor=row(0,0,.44,.88,.38)
    options=[row(1,1,.23,.89),row(1,1,.25,.88),row(2,1,.28,.87),
           row(2,0,.17,.73),row(0,1,.21,.88,.45),row(3,0,.31,.91)]
    keep=e.promote(options,anchor,3)
    assert [r['panel'] for r in keep]==[1,2,3]
    assert e.promote([options[3],options[4]],anchor,6)==[]


def test_lighting_provenance_links_each_promotion_to_its_measurement_and_cannot_change_decision():
    from scripts import eye_meter as e
    from copy import deepcopy
    raw=e.settings(subject(),'eye','source')
    def row(n,total):
        return dict(panel=n,look=1,total=total,alignment=.81,aperture=dict(near_black=.085),weights=[1.]*7)
    anchor=row(0,.51)
    proposals=[row(1,.432),row(3,.321)]
    data=e.provenance(raw,dict(eye='correct'),anchor,proposals)
    assert len(data['profiles'])==2
    assert data['profiles'][0]['name']=='bounce_01'
    assert data['profiles'][0]['companion']['location']==raw['panels'][3]['location']
    e.check_plan(data,raw,dict(eye='correct'))
    for key in ('base','trials','profiles','inputs','selected'):
        report=deepcopy(data)
        report[key]={}
        with pytest.raises((ValueError,KeyError)):
            e.check_plan(report,raw,dict(eye='correct'))


def test_glare_control_uses_matching_camera_with_independent_meter_settings(tmp_path,monkeypatch):
    from scripts import eye_meter as e
    from scripts.common import write
    a=dict(eye='Portrait • front',version='test',lens_mm=36.,resolution=[150,150],
           camera_matrix=np.eye(4).tolist(),position_m=[0.,0.,0.])
    for k in ('front','bare_front'):
        write(tmp_path/k/'camera.json',a)
    monkeypatch.setattr(e,'CP',tmp_path)
    src=tmp_path/'feedback/test'
    src.mkdir(parents=True)
    phase=np.linspace(0.,2*np.pi,40)
    pts=np.stack([(np.cos(phase)+1.4)*130,np.full(40,-800.),np.sin(phase)*120],axis=-1)
    np.savez(src/'optics.npz',rims=np.stack([pts*(1,1,-1),pts*(-1,1,-1)]))
    monkeypatch.setattr(e,'transport',lambda *args:np.ones((150,150,3,3),'f'))
    fn=e.glare_control(tmp_path,e.OPT)
    assert fn(np.ones(3),np.zeros((7,7,7,3)))==0.


def test_light_search_includes_actual_metered_candidates_not_forecast_scores(monkeypatch,tmp_path):
    from scripts import studio_delivery as d
    from scripts import eye_meter as e
    anchor=dict(name=e.OPT['anchor'])
    def recorded(source,place,profile,render):
        assert place==tmp_path/'eye-meter' and profile==anchor and render
        return [dict(name='one_metered_test')]
    monkeypatch.setattr(e,'proposals',recorded)
    result=d.add_fills(None,tmp_path,dict(fill_meter=True,options=[anchor]),True)
    assert [x['name'] for x in result['options']]==[anchor['name'],'one_metered_test']
    assert d.add_fills(None,tmp_path,dict(fill_meter=True,options=[]),True)['options']==[]
    scheduled=d.stages()[0]
    assert {'eye_meter.py','probe_eye_meter.py','studio_memo.py','lens_edge.py',
            'eye-meter.json','lens-edge.json'}<={p.name for p in scheduled.files}
    assert d.LIGHTING['fill_meter'] is True
