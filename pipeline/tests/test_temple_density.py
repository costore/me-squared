import numpy as np
import pytest
from scripts import temple_density as td


def test_projected_edge_is_coherent_through_unseen_blocks():
    y,x=np.mgrid[:190,:89]
    d=x-.279*y-12.8
    val=np.float32(np.where(d>1.,-.132,.089))
    w=np.ones_like(x,'f')
    w[67:88]=0.
    output=td.profile(val,w,d,1.)
    assert np.quantile(output[67:88][d[67:88]>7.],.14)<-.55
    assert np.mean(output[(d>-11.)&(d<-5.)])>.28
    val[67:88]=.0
    np.testing.assert_allclose(output,td.profile(val,w,d,1.),atol=1.e-6)
    assert np.isfinite(td.profile(val,w*0.,d,1.)).all()


def test_isolated_short_hairs_only_relocate_ahead_of_the_dense_edge():
    z=np.linspace(-59.,23.,1601)
    rng=np.random.default_rng(3651)
    revised=z+td.trim(z,rng.normal(size=len(z)),1.)
    np.testing.assert_array_equal(z[z<=3.],revised[z<=3.])
    assert revised.max()<9.8
    assert 4.32<np.median(revised[z>10.])<6.8
    assert np.std(revised[z>10.])>.63
    np.testing.assert_allclose(td.trim(z,z,0.),0.)
    with pytest.raises(ValueError):
        td.trim(z,z,1.3)


def test_signed_taper_preserves_root_and_never_widens_outgoing_tips():
    p=np.zeros((11,5,3),'f')
    p[:,:,0]=np.arange(11)[:,None]
    p[:,:,2]=.7*np.arange(5)
    r=np.broadcast_to(np.linspace(.038,.024,5),(11,5)).astype('f')
    w=np.linspace(-1.,1.,11)
    q,g=td.taper(p,r,w,np.ones(11),[.97,.87,.65,.84])
    np.testing.assert_array_equal(q[:,0],p[:,0])
    np.testing.assert_allclose(q[5],p[5])
    assert q[0,-1,2]<q[5,-1,2]<q[-1,-1,2] and g[0,0]<g[5,0]<g[-1,0]
    assert (np.diff(g,axis=1)<=.000001).all()
    assert np.min(g)>.007 and np.max(g)<.060
    with pytest.raises(ValueError):
        td.taper(p,r,w,np.ones(11),[.8,.3,1.42,.5])


def test_holdout_never_selects_and_profile_guard_must_hold_on_both_sides():
    rows=[dict(fit=1.,held=1.),dict(fit=.83,held=1.14),dict(fit=.87,held=.89)]
    assert td.pick(rows,[2.1,.46,.21])==1
    assert td.pick(rows,[2.1,1.96,.21])==2
    with pytest.raises(td.Inconclusive):
        td.pick(rows,[2.1,2.2,2.08])
