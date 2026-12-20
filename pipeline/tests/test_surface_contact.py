"""Contact at the postauricular groove. Opposed sheets have competing nearest vertices."""
import numpy as np
import pytest
from scripts.anchor import Contact as Legacy


def sheets(cls):
    near=np.array([[0.,0.,0.],[.56,0.,0.],[.56,.56,0.],[.0,.56,0.]])
    far=np.array([[-.36,-.16,2.04],[-.36,.61,2.04],[.51,.61,2.04],[.51,-.16,2.04]])
    q=np.arange(8).reshape(2,4)
    n=np.zeros((8,3))
    n[:4,2]=1.
    n[4:,2]=-1.
    return cls(np.vstack((near,far)),q,n)


def test_nearest_vertex_across_a_gap_can_be_on_the_wrong_sheet():
    p=np.array([[.0,.0,1.049]])
    assert sheets(Legacy).distance(p)[0][0]<0.
    from scripts.surface_contact import Surface
    d,n=sheets(Surface).distance(p)
    assert np.isclose(d[0],.991)
    assert np.allclose(n,[0.,0.,-1.])


def test_signed_normal_is_from_the_winning_triangle():
    from scripts.surface_contact import Surface
    samples=np.array([[.08,.06,z] for z in (-.1,.04,1.8,2.2)]).reshape(2,2,3)
    d,n=sheets(Surface).distance(samples)
    np.testing.assert_allclose(d,[[-.1,.04],[.24,-.16]],atol=1.e-6)
    assert np.allclose(n[...,2],[[1.,1.],[-1.,-1.]])
    assert d.shape==samples.shape[:2] and n.shape==samples.shape


def test_disjoint_nearest_candidates_cannot_create_a_large_gap_jump():
    from scripts.surface_contact import Surface
    x=np.linspace(.0001,.48,191)
    pos=np.stack([x,x*.021+.002,np.full_like(x,1.049)],1)
    gaps,n=sheets(Surface).distance(pos)
    assert gaps.min()>.985
    assert np.max(abs(np.diff(gaps)))<.003


def test_corrupt_contact_never_reaches_the_solver():
    from scripts.surface_contact import Surface
    with pytest.raises(ValueError):
        sheets(Surface).distance(np.array([[0.,0.,np.nan]]))


def test_preserve_joint_and_require_actual_skin_clearance():
    from scripts.postauricular import verify_physical
    def sample(cross=.0,gap=.06):
        return dict(crossings=cross,min_gap_mm=gap)
    old={f'Earpiece.{s}':sample(401,-.25) for s in 'RL'}
    old['Nose rest.L']=sample(0,.014)
    clean={name:sample() for name in old}
    assert verify_physical(old,clean,.115)
    assert not verify_physical(old,dict(clean,**{'Nose rest.L':sample(0,-.001)}),.115)
    assert not verify_physical(old,dict(clean,**{'Earpiece.R':sample(0,.18)}),.115)
    assert not verify_physical(old,dict(clean,**{'Earpiece.L':sample(1,.04)}),.115)


def test_fitted_ear_tips_and_unrelated_fibres_are_checked_separately():
    from scripts.postauricular import endpoints
    s=sheets(__import__('scripts.surface_contact',fromlist=['Surface']).Surface)
    p=np.array([[[.11,.14,-.02],[.11,.14,.4]],[[.12,.17,.04],[.12,.17,-.03]]])
    r= endpoints(s,p)
    assert r['total']==2 and r['unattached']==1 and r['tips_under']==1
