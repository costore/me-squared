import numpy as np


def test_neural_sampling_frames_are_invertible_and_saturated_at_boundaries():
    from scripts.correspondence import active_rect
    a=active_rect(np.array([142.,110.]),[.8,2.],112.,(400,300))
    x,y,w,h=a
    assert w%8==h%8==0 and min(w,h)>=128
    assert x>=0 and y>=0 and x+w<=400 and y+h<=300


def test_displacement_magnitude_rescales_with_image_units():
    from scripts.correspondence import lift
    ab=np.ones((128,184,2),'f')*[2.,-1.]
    flow=lift(ab,(368,384))
    assert flow.shape==(384,368,2)
    assert np.allclose(flow,[4.,-3.])


def test_reciprocal_warp_combines_at_endpoint_and_masks_boundaries():
    from scripts.correspondence import reciprocal
    y,x=np.mgrid[:128,:160]
    step=np.stack([2.+x*.015,-y*.027],2).astype('f')
    start=np.stack([(x-2.)/1.015-x,y/.973-y],2).astype('f')
    mismatch,visible=reciprocal(step,start)
    assert mismatch[visible].max()<.003 and not visible[:,-1].any()
    mismatch,_=reciprocal(step,-step)
    assert mismatch[visible].max()>.035


def test_geometric_median_and_trust_reject_nonrigid_outlier():
    from scripts.correspondence import consensus
    q=np.ones((4,20,12,2))*[2.1,-.8]
    q[1,:,3:]=[-4.,7.]
    q[:,2,2]=np.array([[1.,4.],[3.,-8.],[-6.,7.5],[-9.,5.]])
    valid=np.ones(q.shape[:-1],bool)
    valid[:,1,1]=False
    flow,w=consensus(q,valid.astype('f'),1.3,10.)
    assert np.linalg.norm(flow[6,8]-[2.1,-.8])<.15 and w[6,8]>.5
    assert w[1,1]==0. and w[2,2]<.12


def test_motion_estimate_checked_against_held_translation():
    from scripts.correspondence import compatible
    assert compatible(dict(median=.08,p90=.21,zero=.018,coverage=.96),1.)
    assert not compatible(dict(median=.32,p90=1.8,zero=.25,coverage=.36),1.)


def test_local_control_is_zero_at_edge_and_sign_correct_after_warp():
    from scripts.correspondence import perturb
    y,x=np.mgrid[:302,:416]
    q=np.dstack([x,y,np.ones_like(x)]).astype('f')
    im,d=perturb(q,1.)
    assert d[151,208,1]>1.97 and np.max(np.abs(d[2]))<.013
    assert im[151,208,1]<149.1 and abs(im[2,208,1]-2.)<.024


def test_local_perturbation_detects_trivial_small_flow_in_dissimilar_images():
    from scripts.correspondence import sensitive
    good=np.full((72,80,2),[1.1,2.44])
    assert sensitive(good,good*.92,1.)['accepted']
    measured=sensitive(good,good*.09,1.)
    assert measured['error_median']>2. and not measured['accepted']


def test_selection_requires_verified_weight_set():
    from scripts.correspondence import options
    import pytest
    small=options('small')
    large=options('large')
    assert small['sha256'].startswith('01064c6d') and large['sha256'].startswith('1bb1363a')
    assert large['model'].lower().startswith('raft_large_')
    with pytest.raises(ValueError):
        options('unverified')
