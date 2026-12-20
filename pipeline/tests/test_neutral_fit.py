"""Protect identity updates while transferring the ICT photo expression to a corrected cage."""
import numpy as np
import pytest
from scripts import neutral_fit as r


def test_pose_subtraction_keeps_asymmetric_corrections_but_not_blink():
    photo=np.array([[31.,32.,96.],[36.,31.,93.],[-41.,36.,98.]])
    neutral=photo+[[.2,2.,.05],[.25,1.95,.06],[-.1,.8,.1]]
    diff=np.array([[.6,.13,.49],[.48,.12,.1],[-.6,.19,.81]])
    live=photo+diff
    res=r.estimate(live,photo,neutral,diff)
    assert np.allclose(res,neutral+diff)
    assert np.allclose((res-live),(neutral-photo))
    with pytest.raises(ValueError):
        r.estimate(live+.15,photo,neutral,diff)
    with pytest.raises(ValueError):
        r.estimate(live[:2],photo,neutral,diff)


def test_strand_transport_moves_with_the_root_and_preserves_shape_under_rotation():
    live=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
    rot=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    rest=live@rot+[1.,2.,.04]
    anchor=np.array([[.28,.27,0.]])
    p=np.array([[[.28,.27,-.002],[.28,.30,.006],[.24,.45,.2]]])
    new=r.transport(p,anchor,live,rest)
    assert new==pytest.approx(p@rot+[1.,2.,.04])
    assert np.linalg.norm(new[:,1]-new[:,0])==pytest.approx(np.linalg.norm(p[:,1]-p[:,0]))


def test_triangle_stretch_does_not_change_hair_length():
    live=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
    rest=live*[1.5,2.,1.]
    p=np.array([[[.34,.48,.0],[.34,.51,0.]]])
    out=r.transport(p,p[:,0],live,rest)
    assert out[0,0]==pytest.approx([.51,.96,0.])
    assert np.linalg.norm(np.diff(out,axis=1))==pytest.approx(.03)
    with pytest.raises(ValueError):
        r.transport(p,p[:,0],live,rest*0.)


def test_fold_and_local_scale_are_measured_against_the_photo_cage():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    q=np.array([[0,1,2,3]])
    stats=r.distortion(v,v*1.012,q)
    assert stats['flips']==0 and stats['min_area_ratio']==pytest.approx(1.012**2)
    assert r.distortion(v,v*[-1,1,1],q)['flips']==2


def test_thin_wet_tissue_uses_its_own_topology_instead_of_jumping_across_a_lid():
    v=np.array([[x*.28,y*.21,0.] for y in range(3) for x in range(5)])
    faces=np.array([[i,i+1,i+6,i+5] for i in range(9) if i%5<4])
    displaced=v+[.08,.62,-.061]
    displaced[7]+=[.01,-.857,.12]
    assert r.distortion(v,displaced,faces)['flips']>0
    dst,report=r.tissue(v,displaced,faces,[.58,1.7],.6)
    assert report['before']['flips']>0 and report['after']['flips']==0
    assert report['after']['min_area_ratio']>=.58
    assert report['after']['max_area_ratio']<=1.7
    assert report['support_mm']>0.
    np.testing.assert_allclose((dst-v).mean(0),(displaced-v).mean(0),atol=1.e-6)


def test_preserve_a_film_that_is_already_well_bound():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    q=np.array([[0,1,2,3]])
    d=v+np.array([.17,.05,-.009])
    x,doc=r.tissue(v,d,q,[.58,1.7],.55)
    np.testing.assert_array_equal(x,d)
    assert doc['support_mm']==0.
    with pytest.raises(ValueError):
        r.tissue(v,d*float('nan'),q,[.58,1.7],.55)


def test_sliver_cells_do_not_require_blurring_the_entire_tear_ribbon():
    # Every edge is long but the diagonal of this quad is close to an endpoint.
    p=np.array([[0.,0.,0.],[.8,.011,0.],[1.4,0.,0.],[.7,-.4,0.]])
    m=p+[[.05,.3,.07],[.05,.15,.07],[.06,.27,.07],[.02,.2,.05]]
    q=np.array([[0,1,2,3]])
    assert r.distortion(p,m,q)['flips']==1
    dst,stats=r.tissue(p,m,q,[.56,1.72],.67)
    assert stats['after']['flips']==0 and stats['support_mm']<.76
    assert np.linalg.norm(dst-m,axis=1).max()<.13


def test_local_tear_adjustment_pulls_towards_root_without_moving_the_entire_lid():
    p=np.array([[0.,0.,0.],[2.,0.,0.],[12.,0.,0.]])
    root=np.array([0.,1.,0.])
    hit=np.array([0.,0.,0.])
    d=r.recede(p,root,hit,.4,1.9)
    np.testing.assert_allclose(d[0],[0.,.4,0.])
    assert 0.<d[1,1]<.4 and np.max(abs(d[-1]))<1.e-6
    with pytest.raises(ValueError):
        r.recede(p,hit,hit,.3,2.)
