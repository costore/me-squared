import numpy as np
import pytest
from scripts import standoff as st
from scripts.camera import Camera


def test_similarity_about_fitted_pinhole_preserves_projection_and_eye_relief():
    cam=Camera(1280,1707,[.012,.014,.032,1.,-.4,426.,1855.])
    p=np.array([[9.,16.,110.],[-43.,35.,108.],[7.,45.,109.]])
    eye=cam.origin
    new=st.offset(p,eye,3.17,316.,np.ones(len(p)))
    assert np.allclose(cam.project(p),cam.project(new),atol=1.e-9,rtol=0.)
    assert np.allclose(cam.depth(new),cam.depth(p)*(1.-3.17/316.))
    np.testing.assert_array_equal(st.offset(p,eye,0.,316.,np.ones(len(p))),p)
    with pytest.raises(ValueError):
        st.offset(p,eye,316.,316.,np.ones(len(p)))


def test_fixed_supports_and_bent_neck_are_continuous():
    for k,n,m in [('Pad arm.R',52,14),('Temple.L',90,14)]:
        v=st.factor(k,n*m,n)
        assert np.all(v[:2*m]==1.) and np.all(v[-6*m:]==0.)
        assert np.all(np.diff(v)<=1.e-9) and abs(np.diff(v)).max()<.091
        assert np.array_equal(v.reshape(n,m)[:,0],v.reshape(n,m)[:,-1])
    for k in ('Nose rest.R','Earpiece.L','Pad screw.R','Pad socket.L'):
        assert np.all(st.factor(k,6,None)==0.)
    for k in ('Bridge','Eyewire.R','Lens.L','Hinge.R','Inner bevel.L','Pivot pin.L'):
        assert np.all(st.factor(k,6,None)==1.)
    with pytest.raises(ValueError):
        st.factor('Temple.R',99,90)


def test_schematic_cache_uses_identical_optical_transform():
    rng=np.random.default_rng(91)
    sizes={'rims':(2,48,3),'bridge':(20,3),'supports':(2,52,3),'temples':(2,148,3),
           'shells':(2,2,22,48,3),'hinges':(2,20,3),'radii':(2,48)}
    state={k:rng.uniform(0.,3.,shape) for k,shape in sizes.items()}
    cam=np.array([0.,18.,420.])
    out=st.guides(state,cam,4.,311.)
    assert np.allclose(out['rims'],state['rims']+(cam-state['rims'])*4./311.)
    np.testing.assert_array_equal(out['temples'][:,80:],state['temples'][:,80:])
    np.testing.assert_array_equal(out['supports'][:,-6:],state['supports'][:,-6:])
    assert np.allclose(out['radii']/state['radii'],1.-4./311.)


def test_training_selection_does_not_consult_second_rows():
    base=dict(error=21.,edge=19.,shadow=18.,streak=25.,wider=14.)
    trials=[dict(step=0.,fit=base,held=base),
            dict(step=2.,fit=dict(base,shadow=14.,streak=16.,error=16.),held=dict(base,shadow=44.,streak=39.,error=26.)),
            dict(step=1.,fit=dict(base,shadow=16.,streak=21.,error=19.),held=dict(base,shadow=17.,streak=21.,error=20.))]
    assert st.choose(trials)==1
    assert not st.passed(base,trials[1]['held'])
    assert st.passed(base,trials[2]['held'])


@pytest.mark.parametrize('count',[1880,1960])
def test_current_saddle_retains_original_twenty_sided_sections(count):
    w=st.factor('Pad arm.L',count,52)
    assert np.array_equal(w,st.bend(count//20,st.OPT['pad_bend']).repeat(20))
    assert (w[:180]==1.).all() and (w[-240:]==0.).all()


def test_band_errors_are_spatially_independent():
    rng=np.random.default_rng(114)
    y,x=np.indices((97,131))
    original=np.full(y.shape,.76)
    shadow=np.exp(-((x-.57*y-34.)/4.)**2)
    model=original-.3*shadow
    ctx=dict(px=1.,streak=shadow,weight=np.ones_like(model),rest=1.-shadow,photo=original)
    train,hold=st.partition(y.shape,1.)
    assert not (train&hold).any() and not (train[1:]&hold[:-1]).any()
    a=st.score(ctx,model)
    assert a['fit']['streak']>a['fit']['shadow']
    ctx['photo']=original.copy()
    ctx['photo'][hold]+=rng.normal(0,.15,hold.sum())
    b=st.score(ctx,model)
    assert a['fit']==b['fit'] and a['held']!=b['held']
    ctx['photo']=original
    c=st.score(ctx,original-.15*shadow)
    assert st.passed(a['fit'],c['fit']) and st.passed(a['held'],c['held'])


def test_reuse_requires_identical_lenses_and_light():
    info=dict(camera={'zoom':1.},light={'led':6},material={'roughness':.5},glasses={},eyes={},native={},
              optical_scene={'filament':{'beard':'brown'},'coating':1})
    assert st.applies(info,dict(info,native={'facial_fibres':{}},
                optical_scene={'filament':{'beard':'black'},'coating':1}))
    assert not st.applies(info,dict(info,light={'led':4}))
    assert not st.applies(info,dict(info,optical_scene={'coating':.4}))
