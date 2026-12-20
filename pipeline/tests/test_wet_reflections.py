import numpy as np
import pytest
from scripts.wet_reflections import angular_basis, pursue, supported_peak, screen_fields


def test_angular_response_respects_parallax_fresnel_and_occlusion():
    # identical directions at the same origin, then an offset, reverse emitter and rear passage
    p=np.array([[.0,-.104,.033]]*5)
    p[2,0]+=.31
    d=np.array([[.0,-1.,0.]]*5)
    d[3,1]=1.
    k=np.array([0,2,2,0,1])
    angle=np.ones(5)
    m=dict(location=[0.,-.73,.033],size=[.12,.15],tilt=0.,mullion=.01)
    f=angular_basis(p,d,k,angle,m)
    assert f[1]>f[0]>0. and f[0]>f[4]
    assert f[2]==0. and f[3]==0.


def test_matching_pursuit_shares_light_across_eyes_and_skips_duplicate_emitter():
    rng=np.random.default_rng(934)
    B=rng.normal(.0,1.,(180,6)).clip(0,1)
    B[:,5]=B[:,3]
    target=B[:,3]*.7+B[:,1]*.41
    target[:30]=B[:30,4]*2.
    weight=np.ones(180)
    weight[:30]=0.
    selected=pursue(B,target,weight,4,.0000005)
    assert sorted(selected)==[1,3]
    assert not pursue(B,-target,weight,3,.0)


def test_held_highlights_cannot_determine_the_lamp_positions():
    rng=np.random.default_rng(791)
    photo=rng.normal(.2,.03,(77,97))
    image=np.full_like(photo,.20)
    tiles=rng.random(photo.shape)>.82
    w=(~tiles).astype(float)
    a=supported_peak(photo,image,w,1.)
    photo[tiles]=1.
    b=supported_peak(photo,image,w,1.)
    assert np.max(abs(a-b))<1.e-7
    assert np.all(b[tiles]==0.)


def test_entrance_field_tracks_each_measured_dark_ring_with_lids_excluded():
    rings=np.array([[37,32,14],[113,31,15]])
    region=np.ones((72,150))
    region[:28]=.0
    weights=screen_fields(region,rings)
    assert weights.shape==(2,72,150)
    assert np.max(weights[:,:28])==0.
    assert np.argmax(weights[:,31,37])==0 and np.argmax(weights[:,31,113])==1
    assert weights[0,31,37]>weights[0,31,51]>weights[0,31,74]


def test_retina_gradient_excludes_pixels_hidden_from_fit_and_uses_signed_response():
    from scripts.wet_reflections import coating
    rng=np.random.default_rng(3011)
    shape=(28,44)
    field=rng.uniform(-.012,.028,(*shape,3,5))
    actual=rng.uniform(.018,.42,(*shape,3))
    goal=rng.uniform(.054,.41,(*shape,3))
    w=rng.uniform(.001,.84,shape)
    hold=w<.25
    w[hold]=0.
    x=rng.uniform(.12,1.,(5,3))
    data=dict(origin=actual,basis=field,target=goal,w=w,w0=np.zeros_like(x),material=2,
              px=.93,camera=dict(gamma=.68,exposure=.12))
    def f(z):
        return coating(z,data,.0000018)
    cost,grad=f(x.ravel())
    goal[hold]=1.
    assert f(x.ravel())[0]==pytest.approx(cost,abs=1.e-12)
    for i in range(x.size):
        step=np.eye(x.size)[i]*1.e-5
        value=(f(x.ravel()+step)[0]-f(x.ravel()-step)[0])/2.e-5
        assert value==pytest.approx(grad[i],abs=2.e-8,rel=.00031)


def test_physical_powers_are_nonnegative_and_tissue_changes_remain_bounded():
    from scripts.wet_reflections import settings
    old=dict(roughness=.021,old=[dict(color=[.6,.9,1.],radiance=1.6)],added=[dict(radiance=2.)],tissue=['Iris.R'])
    proposed=np.array([[.13,.2,.07],[.0,.0,.0],[.96,.97,.98]])
    result,scale=settings(old,proposed)
    assert len(result['panels'])==1
    assert max(result['panels'][0]['color'])==pytest.approx(1.)
    assert scale['Iris.R'][1]==pytest.approx(.97)
    proposed[0,1]=-.1
    with pytest.raises(ValueError):
        settings(old,proposed)
    proposed[0,1]=.18
    proposed[-1,1]=2.8
    with pytest.raises(ValueError):
        settings(old,proposed)


def test_held_highlights_and_both_eyes_must_be_preserved():
    from scripts.wet_reflections import guarded
    base=dict(loss=.11,light=.17,broad=.04,tint=.02,eye=[.107,.113],held=.117,clip=.00015)
    new=dict(base,loss=.101,light=.147,held=.104)
    assert guarded(base,new)
    assert not guarded(base,dict(new,eye=[.12,.071]))
    assert not guarded(base,dict(new,clip=.006))
    assert not guarded(base,dict(new,light=.176))
    assert not guarded(base,dict(new,held=.1171))


def test_fitting_noise_cannot_create_monochromatic_lights_or_overdarken_the_sclera():
    from scripts.wet_reflections import physical
    raw=np.array([[1.,.04,.0],[.35,.21,.31],[.0,.0,.0],[.78,.825,.82],[.83,.94,.924]])
    q=physical(raw,['Sclera.R','Iris.R'])
    assert q[0].min()>.22 and np.isclose(q[0].max(),1.)
    np.testing.assert_allclose(q[1:3],raw[1:3])
    assert np.min(q[3])>=.88
    assert q[3].max()-q[3].min()<.056


def test_stochastic_exposures_have_a_contiguous_policy_for_noise_suppression():
    from scripts.wet_reflections import denoised_effect
    response=np.zeros((115,120,3),'f')
    response[32:44,69:85]=.052
    response[53,57]=.01
    clean=denoised_effect(response)
    assert np.mean(clean[34:41,71:80])>.045
    assert clean[53,57].max()<.0055 and np.isfinite(clean).all()


def test_full_camera_compares_iris_region_to_corresponding_baseline(monkeypatch,tmp_path):
    from scripts import wet_reflections as wet,analyze_photos,complexion
    data=dict(dino=np.array([.09,.089]),aligned=np.array([.91,.91]),
              delta_e=np.array([[7.,3.,6.],[6.8,3.1,6.1]]))
    monkeypatch.setattr(complexion,'consistency',lambda *args:data)
    monkeypatch.setattr(analyze_photos,'selected',lambda:[dict(rgb=np.zeros((4,4,3)))])
    monkeypatch.setattr(wet,'region',lambda v:dict(box=np.s_[:,:],goal=None))
    monkeypatch.setattr(wet,'load_rgb',lambda *args:np.ones((4,4,3)))
    monkeypatch.setattr(wet,'rating',lambda *args:{})
    monkeypatch.setattr(wet,'guarded',lambda *args:True)
    assert wet.criterion(tmp_path,tmp_path,{},{} )[0]
    data['delta_e'][1,0]=7.01
    assert not wet.criterion(tmp_path,tmp_path,{},{} )[0]
