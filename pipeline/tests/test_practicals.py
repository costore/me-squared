import numpy as np
import pytest
from scripts import practicals as p


def test_luminaries_center_on_estimated_sources_and_include_two_widths():
    basis=[dict(azimuth=-37.,elevation=49.,position=[-.4,-.2,.4],target=[0.,-.066,.033])]
    original=[dict(position=None,energy=.405,color=[1.,.93,.83])]
    lamps,w=p.design(original,basis,p.OPT)
    same=[x for x in lamps if x['position']==basis[0]['position']]
    assert len({x['diameter'] for x in same})>=2
    assert len(lamps)==len(set(x['path'] for x in lamps))==len(w)
    assert np.count_nonzero(np.linalg.norm(w,axis=1))==1
    assert all(row.get('diameter',.05)>.017 for row in lamps)


def test_cross_sections_recover_darkness_and_signed_shift():
    path=[[35,57],[119,57],[221,57]]
    trace=[dict(polyline=path,width=26,feather=5,strength=1.)]
    y,x=np.mgrid[:142,:250].astype('f')
    signal=.63-.19*np.exp(-((y-59.)/5.)**2)
    pos,w,u,v=p.sections(trace,1.)
    profiles=p.scan(signal,pos)
    assert profiles.shape[:2]==w.shape
    contrast=p.darkness(profiles,u)
    assert np.median(contrast)>.10
    assert np.max(abs(u[np.argmin(profiles,1)]*v-2))<1.1
    assert np.min(w)>0


def test_profile_refit_must_be_valid_on_unseen_sites():
    rng=np.random.default_rng(27)
    x=rng.random((145,6))
    a=np.array([.19,.56,0.,0.,.05,.001])
    target=x@a
    worse=np.array([.5,.28,.02,.02,.04,.03])
    y=p.robust(x[:95],target[:95],np.ones(95),worse,.00004,.02)
    assert (y>=0.).all()
    assert np.max(abs(x[95:]@y-target[95:]))<.002


def test_iris_only_observations_do_not_determine_light():
    w=np.zeros((22,26),'f')
    with pytest.raises(ValueError):
        p.indices(w,w,w,640,24)


def test_lighting_features_are_linear_in_radiance_and_reject_mask_edges():
    y,x=np.mgrid[:156,:260].astype('f')
    base=np.stack([x/301,y/236,(x+y)/480],2).astype('f')
    ids=np.flatnonzero((x>24)&(y>30)&(y<145)&(x<242))[:577]
    trace=[dict(polyline=[[30,84],[128,95],[222,119]],width=21,feather=5,strength=1.)]
    pos,_,u,_=p.sections(trace,1.)
    def descriptor(im):
        return p.features(im,ids,pos,u,[1.,3.,10.])
    val=descriptor(base)
    assert len(val)==6 and all(np.isfinite(v).all() and v.shape[-1]==3 for v in val)
    for a,b,c in zip(val,descriptor(base*.29),descriptor(base*.71)):
        np.testing.assert_allclose(a,b+c,atol=1.3e-6)


def test_display_inverse_satisfies_camera_gamma_and_exposure():
    image=np.random.default_rng(18).uniform(.1,.9,(17,41,3)).astype('f')
    fitted=p.to_linear(image,.74,.19)
    display=p.to_display(fitted,.74,.19)
    np.testing.assert_allclose(display,image,atol=2.e-6)


def test_lamp_solution_does_not_drift_fixed_reflections():
    design=[dict(position=[0.,.52,.25],energy=10.,diameter=.4),dict(position=None,energy=.9)]
    flux=np.array([[.70,.61,.54],[0.,0.,0.]])
    lamps=p.active_lamps(flux,design)
    assert len(lamps)==1 and np.isclose(lamps[0]['energy'],7.)
    np.testing.assert_allclose(lamps[0]['color'],[1.,.61/.70,.54/.70])


def test_search_resume_requires_same_lighting_problem(tmp_path):
    data={'signature':'v1','gamma':.692,'weight':.91,'gains':[[1.,.98,.98]],'loss':.2}
    p.record(tmp_path,data)
    assert p.resume(tmp_path,.692,.91,'v1')==data
    assert p.resume(tmp_path,.692,.91,'v2') is None
    assert p.resume(tmp_path,.692,.90,'v1') is None
