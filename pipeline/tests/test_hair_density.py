import numpy as np
from scipy import sparse


def test_swept_fibre_area_conserved_and_hidden_segments_excluded():
    from scripts.hair_density import footprint
    t=np.linspace(0,1,11)
    x=np.array([[9.18],[17.5]])+.0*t
    lines=np.stack([x,7.+14.*t+.0*x],-1)
    keep=np.ones_like(x)
    keep[1]=0.
    A=footprint(lines,np.full_like(x,.37),keep,(40,50),2)
    np.testing.assert_allclose(A.sum(axis=0).A.ravel(),[.37*14./4.,0.],atol=.0001)
    assert (A.data>=0).all() and A.shape==(20*25,2)


def test_sparse_thickness_solver_matches_only_visible_fibres_and_obeys_radius_limit():
    from scripts.hair_density import solve_radii
    rng=np.random.default_rng(44)
    weights=sparse.random(260,26,density=.28,random_state=3,format='csr')
    A=sparse.hstack([weights,sparse.csr_matrix((260,1))],format='csr')
    truth=np.r_[rng.uniform(.05,1.41,26),0.]
    target=A@truth
    target[:7]=100.
    trust=np.ones_like(target)
    trust[:7]=0.
    prior=np.full_like(truth,.61)
    solution,result=solve_radii([dict(design=A,weight=trust,target=target,alpha=1.)],prior,
                              dict(upper=1.39,regularization=.00025,robust=.28,iterations=180))
    assert np.max(solution)<=1.39000001 and np.min(solution)>=0.
    assert np.mean(abs(solution[:-1]-truth[:-1]))<.012
    assert abs(solution[-1]-.61)<1.e-5
    assert result['error_after']<.017*result['error_before']


def test_guides_follow_optical_signal_without_global_contrast_adjustment():
    from scripts.hair_density import optical_depth
    bg=np.full((64,96),.54)
    target=bg.copy()
    target[5:20,8:30]=.16
    depth=optical_depth(bg,target,.032)
    assert depth[9,18]>.82 and np.min(depth)==0 and np.max(depth)<3.4


def test_restore_coverage_uses_original_strands_at_unobserved_angles():
    from scripts.coverage import anchored
    rng=np.random.default_rng(22)
    p=rng.normal(size=(220,5,3))
    p[:,:,1]+=101.
    p[:,:,2]+=61.
    r=np.full((220,5),.038)
    trial=p[::3].copy()
    trial[:,-1,0]+=.45
    new,radius,info=anchored(p,r,trial,r[::3]*1.25,.62,.85)
    assert len(new)==len(p)
    np.testing.assert_allclose(new[:,0],p[:,0],atol=1.e-5)
    assert np.min(radius)>=.85*.038-1.e-7
    assert info['restored']+len(trial)==len(p)
    assert info['matched']==len(trial)
