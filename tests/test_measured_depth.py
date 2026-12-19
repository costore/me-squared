import numpy as np
import pytest


def plane(n=18):
    x,y=np.mgrid[:n,:n].astype('f')
    points=np.c_[x.ravel(),y.ravel()]*3.94
    a=np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
    return points,np.stack([a,a+1,a+n+1,a+n],1)


def test_probes_excitate_both_surface_slopes_with_antithetic_pairs():
    from scripts.measured_depth import design,slope
    xy,q=plane()
    p=design(xy,np.ones(len(xy)),1.,.104,[39.,61.])
    assert p.shape==(len(xy),10)
    assert np.max(abs(p))<=.10401
    coeff=slope(p,q)
    assert coeff.shape==(len(q),10,2)
    ratio=np.linalg.svd(coeff[:,:8],compute_uv=False)
    assert np.min(ratio[:,1]/ratio[:,0])>.36


def test_empirical_row_operator_recovers_signed_response_and_detects_nonlinearity():
    from scripts.measured_depth import design,slope,fit_rows
    xy,q=plane(32)
    p=design(xy,np.ones(len(xy)),1.,.12,[31.,55.])
    grad=slope(p,q)
    gx,gy=xy[q].mean(1).T
    s=np.c_[np.cos(.14*gx),np.sin(.08*gy)]
    y=np.einsum('qnj,qj->qn',grad,s)
    jac,stats=fit_rows(p,q,y,.00012)
    assert stats['valid'].mean()>.97
    assert np.percentile(stats['relative'],75)<.029
    assert np.allclose(jac@np.ones(len(xy)),0,atol=2.e-6)
    assert np.mean(abs(jac@p-y))<np.mean(abs(y))*.014
    y[:,-2:]*=-.77
    _,bad=fit_rows(p,q,y,.00012)
    assert bad['valid'].mean()<.01


def test_no_random_forcing_where_no_calibration_received():
    from scripts.measured_depth import design,fit_rows
    xy,q=plane(7)
    p=design(xy,np.zeros(len(xy)),1.,.08,[35.,53.])
    jac,stats=fit_rows(p,q,np.ones((len(q),10)),0.00001)
    assert not np.any(stats['valid']) and np.allclose(jac.toarray(),0.)
    assert np.isfinite(stats['relative']).all()


def test_filtered_loss_excludes_held_tiles_from_both_colour_and_band():
    from scripts.measured_depth import radiometric_target
    rng=np.random.default_rng(17)
    a=rng.uniform(.25,.64,(126,148,3)).astype('f')
    b=.8*a
    visible=np.ones(a.shape[:2],'f')
    visible[18:31,17:56]=0.
    one=radiometric_target(a,b,visible,1.)
    a[visible==0]=0.
    two=radiometric_target(a,b,visible,1.)
    assert one.shape==visible.shape and np.isfinite(one).all()
    assert np.max(abs(one-two))<1e-5
    assert np.mean(abs(one[visible>0]))<.055


def test_inactive_and_contact_zones_stay_fixed_during_robust_solve():
    from scripts.measured_depth import recover,fit_rows,design,slope
    xy,q=plane()
    xyz=np.c_[xy/4.,np.zeros(len(xy))]
    p=design(xy,np.ones(len(xy)),1.,.08,[47.,52.])
    y=slope(p,q)@np.array([.35,.74])
    J,res=fit_rows(p,q,y,.000083)
    w=np.ones(len(xy))
    w[:30]=0.
    t=np.sin(xy[:,0]*.19+xy[:,1]*.011)*.117
    dy=J@t
    options=dict(limit_mm=.21,iterations=3,cut=.042,rigid=.03,curve=.027,stiff=.018,gain=.92)
    move,s=recover(xyz,q,w,J,dy,np.ones(len(q)),options)
    assert np.max(abs(move))<.211 and np.allclose(move[w==0],0.)
    assert s['estimated_rms']<s['original_rms']*.42


def test_occulders_and_dark_contacts_are_protected_from_a_colour_residual():
    from scripts.measured_depth import protected_support
    h,w=145,239
    parts={k:np.zeros((h,w),'f') for k in ('brow','frame','nostrils','eyes','scalp','lip')}
    parts['skin']=np.ones((h,w),'f')
    parts['frame'][:,108:118]=1.
    parts['nostrils'][73:90,40:52]=1.
    parts['lip'][-30:,125:175]=1.
    contact=np.zeros((h,w),'f')
    contact[125,130:173]=1.
    cast=np.zeros_like(contact)
    cast[:36,188:207]=1.
    m=protected_support(parts,contact,cast,1.)
    for x,y in ((113,27),(49,80),(150,125),(195,16)):
        assert m[y,x]<.01
    assert m[132,195]>.9 and m[40,36]>.967 and m.min()>=0. and m.max()<=1.
