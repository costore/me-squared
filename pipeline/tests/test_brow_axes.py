"""Preserve the orientation of projected hairs under changes in density at both camera sizes."""
import pytest
import numpy as np
from scripts import brow_axes as b


def test_optical_calibration_requires_fresh_same_material_witnesses():
    probe=lambda n:dict(params=[n],finish=dict(reflection=.3))
    a=[probe(n) for n in range(14)]
    links=[dict(ring='probe',index=5),dict(ring='screen',index=6)]
    assert b.retrieve(dict(probe=a,screen=a),links)==[a[5],a[6]]
    with pytest.raises(ValueError):
        b.retrieve(dict(probe=a,screen=a),links*2)
    a[6]['finish']['reflection']=.2
    with pytest.raises(ValueError):
        b.retrieve(dict(probe=a,screen=a),links)


def test_prior_allows_same_direction_contrast_and_resists_cross_strokes():
    y,x=np.mgrid[:58,:65]
    w=np.ones_like(x,float)
    image=.4+.14*np.cos(.72*x)
    fn=b.direction(image,w,1.)
    u=.01*np.sin(.72*y)
    v=.01*np.cos(.72*x)
    assert fn(v)[0]<fn(u)[0]*.04
    rng=np.random.default_rng(391)
    d=rng.normal(0.,.01,x.shape)
    h=2.e-6
    assert np.sum(fn(u)[1]*d)==pytest.approx((fn(u+h*d)[0]-fn(u-h*d)[0])/(2.*h),rel=2.e-6)


def test_selection_uses_training_at_both_scales():
    def entry(train,test):
        return dict(fit=dict(total=train),held=dict(total=test))
    a=[entry(.13,.18),entry(.102,.18),entry(.113,.18)]
    b2=[entry(.17,.201),entry(.172,.196),entry(.15,.209)]
    assert b.elect(a,b2)==2
    assert b.elect(a,a)==1
    with pytest.raises(ValueError):
        b.elect(a,b2[:-1])


def test_common_fit_cannot_consult_withheld_pixel_values():
    from scipy.sparse import csc_matrix
    rng=np.random.default_rng(20)
    sz=(49,63)
    base=rng.uniform(.29,.51,sz)
    m=np.zeros((*sz,5))
    for i in range(5):
        m[7:38,i*9+13,i]=-.121
    desired=np.array([.25,.1,-.26,.08,-.18])
    y,x=np.indices(sz)
    w=(x%5!=0)
    ctx=dict(photo=base+m@desired,primary=np.ones(sz),held=~w,
             px=1.,ids=np.arange(5),r=np.full((5,11),.035))
    basis=csc_matrix(m.reshape(-1,len(desired)))
    frames=[(basis,base),(basis*.96,base)]
    parms=[.5,.3,.04,.08,.25]
    sol,stats=b.solve(ctx,frames,parms)
    # The entire fourth strand is hidden in both fits (x = 40).
    visible=np.array([w[9,i*9+13] for i in range(5)])
    assert visible.tolist()==[True,True,True,False,True]
    assert stats['after']<stats['before'] and np.max(abs(sol[visible]-desired[visible]))<.041
    assert sol[3]==0.
    ctx['photo'][~w]=.0
    assert np.allclose(b.solve(ctx,frames,parms)[0],sol,atol=1.e-8)
