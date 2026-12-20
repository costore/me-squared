import numpy as np
from scripts.pinna_surface import support, residual, correspondence, robust_combine, preserve


def test_relative_scan_preserves_depth_bias_and_plane_but_transfers_a_fold():
    y,x=np.mgrid[:89,:79].astype('f')
    old=np.sin(x/12.)+np.sin(y/13.)
    target=old+2.8+.03*x-.04*y
    valid=np.ones_like(x)
    d=residual(old,target,valid,3.,1.63)
    assert np.max(abs(d))<.00091
    target[37:49,24:31]+=1.48
    d=residual(old,target,valid,3.,1.63)
    assert d[44,27]>.7


def test_exposed_photo_points_and_spectacle_contacts_are_locked():
    seen=np.array([1.,.12,.0,.0,.0])
    distance=np.array([13.,1.8,2.,4.,12.])
    stop=preserve(seen,distance)
    assert np.all(stop[:3]==0.) and stop[-1]>.93
    assert np.all((stop>=0.)&(stop<=1.))


def test_one_bad_oblique_view_cannot_define_a_ridge():
    shifts=np.array([[-.38,-.12,.34],[.13,-.113,.33],[.14,-.112,-2.37],[.143,-.096,.336]])
    weights=np.ones_like(shifts)
    weights[:,1]=0.
    v,c=robust_combine(shifts,weights,.16)
    assert v[0]>.06 and v[1]==0. and v[2]>.25
    assert c[1]==0 and c[0]>.37


def test_mask_protects_lateral_skull_and_external_extremes():
    assert support(np.array([29.,0.,-38.]),np.array([3.,42.,10.])).max()==0.
    assert support(np.array([-3.]),np.array([15.]))[0]>.95


def test_mutual_alignment_prior_does_not_drift_on_an_exact_match():
    y,x=np.mgrid[:87,:124].astype('f')
    data=np.sin(x/12.)*np.sin(y/16.)
    aligned,alignment=correspondence(data,data.copy(),np.ones_like(x),4.)
    assert np.mean(abs(aligned-data))<.0005
    assert np.linalg.norm(alignment['offset_mm'])<.003


def test_local_area_constraint_saves_other_features_from_global_damping():
    from scripts.pinna_surface import limit_step
    v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[3,0,0],[4,0,0],[4,1,0],[3,1,0]],'f')
    q=np.array([[0,1,2,3],[4,5,6,7]],np.int32)
    motion=np.zeros_like(v)
    motion[1]=[-1.29,0.,0.]
    motion[5]=[.045,.12,.08]
    updated,stats=limit_step(v,v,q,motion)
    assert stats['initial_folds']>0 and stats['limited_vertices']>=1
    assert updated[1,0]>.31
    assert np.linalg.norm(updated[5]-v[5]-motion[5])<.0001
    assert np.array_equal(updated[[0,2,3,4,6,7]],v[[0,2,3,4,6,7]])
