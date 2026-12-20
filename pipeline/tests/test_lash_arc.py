import numpy as np
import pytest
from scripts import lash_arc as lash


def shafts(n=88,reverse=1):
    p=np.zeros((n,17,3),'f')
    p[:,:,0]=reverse*np.linspace(17.,43.,n)[:,None]
    p[:,:,1]=32.-np.linspace(0.,1.5,17)[None,:]
    p[:,:,2]=91.+np.linspace(0.,3.,17)[None,:]
    r=np.broadcast_to(np.linspace(.022,.001,17,dtype='f'),p.shape[:2]).copy()
    return p,r


def test_arc_lock_roots_tangents_and_segment_length():
    p,r=shafts()
    k=[15.,5.,.4,1.21,.18]
    q,h=lash.bend(p,r,k,232)
    np.testing.assert_array_equal(p[:,:3],q[:,:3])
    np.testing.assert_array_equal(r[:,:3],h[:,:3])
    np.testing.assert_allclose(np.linalg.norm(np.diff(p,axis=1),axis=-1),
             np.linalg.norm(np.diff(q,axis=1),axis=-1),atol=9.e-6)
    assert (q[:,-1,1]-p[:,-1,1]).mean()>.13
    assert (q[:,-1,0]-p[:,-1,0]).mean()>.03
    assert np.std(q[:,-1,1])>.014 and np.std(q[:,-1,0]-p[:,-1,0])>.018
    assert (h>0).all() and h[:,6].mean()>r[:,6].mean()
    a,b=lash.bend(*shafts(reverse=-1),k,232)
    np.testing.assert_allclose(q*[-1.,1.,1.],a,atol=.00003)
    np.testing.assert_array_equal(h,b)
    with pytest.raises(ValueError):
        lash.bend(p,r,[0.,0.,.5,3.,.4],49)


def test_zero_trial_is_bit_identical_and_lid_blocks_are_independent():
    p,r=shafts(462)
    q,h=lash.deform(p,r,0)
    assert np.array_equal(q,p) and np.array_equal(h,r)
    q,h=lash.deform(p,r,1)
    assert not np.array_equal(p[0],q[0])
    assert not np.array_equal(p[188],q[188])
    with pytest.raises(ValueError):
        lash.deform(p[:-1],r[:-1],1)


def test_test_columns_do_not_leak_into_training_through_filters():
    shape=(86,482)
    rng=np.random.default_rng(733)
    truth=rng.uniform(.06,.9,shape)
    ctx=lash.context_from_arrays(truth,np.ones(shape),np.ones(shape),1.)
    init=lash.evaluate(ctx,truth)
    shifted=truth.copy()
    shifted[:,ctx['held']]=.0
    changed=lash.evaluate(ctx,shifted)
    assert init['fit']==changed['fit']
    assert changed['held']['error']>init['held']['error']+.017


def test_preselection_is_independent_of_unused_columns_with_contact_protection():
    ref=dict(error=.044,upper=.038,lower=.05,texture=.022,shadow=.03)
    good={k:v*.91 for k,v in ref.items()}
    even={k:v*.78 for k,v in ref.items()}
    rows=[dict(fit=ref,held=ref,ok=True),dict(fit=good,held=even,ok=True),dict(fit=even,held=ref,ok=False)]
    assert lash.choose(rows)==1
    rows[1]['held']={k:3*v for k,v in ref.items()}
    assert lash.choose(rows)==1
    assert not lash.improvement(*rows[:2])
    rows[1]['fit']['upper']=.061
    assert lash.choose(rows)==0


def test_shorter_native_lashes_preserve_all_three_embedded_radius_and_position_samples():
    p,r=shafts(462)
    p=p[:,:13].copy()
    r=np.full(p.shape[:2],.046,'f')
    for i in range(len(lash.OPT['rows'])):
        q,h=lash.deform(p,r,i)
        np.testing.assert_array_equal(q[:,:3],p[:,:3])
        np.testing.assert_array_equal(h[:,:3],r[:,:3])
        assert h.max()<=.062 and h.min()>0.
    assert not np.array_equal(h[:,5:],r[:,5:])


def test_calibre_never_exceeds_limit_on_thick_lashes_or_rescales_the_base():
    p,r=shafts()
    r[:,:9]=.054
    q,h=lash.bend(p,r,[19.,5.,.4,1.4,.58],2121)
    assert h.max()<=.062
    assert np.all(h[:,:3]==r[:,:3])
    assert np.mean(h[:,7])>np.mean(r[:,7])
    with pytest.raises(ValueError):
        lash.bend(p,r*2,[12.,7.,.5,1.,.2],40)
