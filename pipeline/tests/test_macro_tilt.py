"""Macro framing should improve the visible surface without moving the photographed point."""
import numpy as np
import pytest
from scripts import macro_tilt as t


def test_registered_origin_and_camera_axis_keep_the_same_skin_at_the_image_centre():
    anchor=np.float64([.035,-.092,.003])
    for phi,el in [(35.,-5.),(30.,5.),(44.,-9.)]:
        M=t.pose(anchor,.228,phi,el)
        R=M[:3,:3]
        assert R.T@R==pytest.approx(np.eye(3),abs=1.e-12)
        assert np.linalg.det(R)==pytest.approx(1.)
        px,z=t.project(anchor[None],M,120.)
        assert np.linalg.norm(px)<1.e-12
        assert z[0]==pytest.approx(.228)
        assert t.original(M)==pytest.approx((phi,el),abs=1.e-9)


def test_robust_camera_alignment_for_sloping_skin_with_silhouette_outliers():
    centre=np.array([.038,-.096,.005])
    y,x=np.mgrid[-.016:.016:29j,-.024:.024:43j]
    R=t.pose(centre,.23,41.,1.)[:3,:3]
    points=centre+np.stack((x,y,0*x),2).reshape(-1,3)@R.T
    weight=np.ones(len(points))
    weight[:22]=.03
    points[:22,2]+=.012
    initial=t.pose(centre,.23,34.,-6.)
    record=t.fit(points,weight,centre,initial,120.)
    assert record['qualified']
    assert record['incumbent']['p85_px']>2.
    assert record['candidate']['p85_px']<.6
    assert record['offset'][0]==pytest.approx(7.,abs=1)
    assert record['offset'][1]==pytest.approx(7.,abs=1)
    assert record['candidate']['inside']>.97


def test_no_view_change_for_a_flat_registered_plane_or_missing_depth():
    centre=np.zeros(3)
    init=t.pose(centre,.22,31.,-4.)
    points=np.random.default_rng(8).uniform(-.015,.015,(900,3))
    points[:,2]=0.
    points=points@init[:3,:3].T
    assert not t.fit(points,np.ones(900),centre,init,120.)['qualified']
    with pytest.raises(ValueError):
        t.fit(points[:9],np.ones(9),centre,init,120.)


def test_sensor_coordinates_run_down_from_the_top():
    centre=np.float64([.038,-.096,.005])
    M=t.pose(centre,.22,34.,-6.)
    sample=centre+M[:3,0]*.003-M[:3,1]*.007
    uv,d=t.project(sample[None],M,120)
    assert uv[0]==pytest.approx(np.array([.003,.007])*120./36./.22)


def test_only_accept_a_camera_change_that_improves_other_focus_tests():
    choice=dict(qualified=True)
    stats=lambda a:[dict(loss=v,noise=.08,coherence=.94) for v in a]
    base=stats([.32,.41,.19,.53])
    alt=stats([.24,.25,.21,.36])
    assert t.assess(choice,base,alt)['approved']
    alt[-1]['noise']=.57
    assert not t.assess(choice,base,alt)['approved']
    alt=stats([.19,.23,.35,.14])
    assert not t.assess(choice,base,alt)['approved']
    with pytest.raises(ValueError):
        t.assess(choice,base,alt[:1])
    assert not t.assess(dict(qualified=False),base,stats([.14]*4))['approved']


def test_transform_retains_intrinsics_and_centre_and_rejects_shear():
    centre=np.array([.038,-.096,.005])
    M=t.pose(centre,.23,31.,-4.)
    rec=dict(matrix=M.tolist(),distance_m=.23,centre_m=centre.tolist(),lens=120.)
    assert np.allclose(t.validate(rec,120.),M)
    with pytest.raises(ValueError):
        t.validate(rec,100.)
    rec['matrix'][0][1]+=.02
    with pytest.raises(ValueError):
        t.validate(rec,120.)


def test_delivery_preserves_an_approved_aperture_if_tilt_fails_and_requires_the_same_frame():
    from scripts import sensor_review as sr
    aperture=dict(accepted=True,fit=dict(focus_m=.231,f_stop=32.,samples=11),measured_ratio=.91)
    choice=dict(approved=False)
    assert sr.pick(aperture,choice)==aperture
    choice.update(approved=True,ratio=.81,candidate=dict(focus_m=.220,f_stop=32.,samples=500,
         centre_m=[0,0,0],lens=120.,distance_m=.22,matrix=t.pose(np.zeros(3),.22,36.,3.).tolist()))
    assert sr.pick(aperture,choice)['fit']==choice['candidate']
    assert sr.pick(aperture,choice)['accepted']
    assert sr.pick(dict(aperture,accepted=False),choice)['measured_ratio']==.81
    with pytest.raises(ValueError):
        sr.pick(aperture,dict(choice,ratio=1.3))


def test_all_delivery_stages_that_use_the_tilt_are_tracked():
    from scripts import delivery
    stages={k.label:{p.name for p in k.files} for k in delivery.stages()}
    assert {'probe_macro_tilt.py','macro_tilt.py','sensor_review.py','macro-tilt.json'}<=stages['studio']
    assert {'macro_tilt.py','macro-tilt.json'}<=stages['assembly']
