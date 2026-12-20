"""A physical tangent displacement, with exact anchors and measured subpixel controls."""
import numpy as np
import pytest
from scripts import brow_vectors as b
from scripts.camera import Camera


def scene():
    cam=Camera(100,90,np.array([0.,0.,0.,0.,0.,400.,1200.]))
    p=np.zeros((7,11,3),'f')
    p[:,:,0]=np.linspace(-2.,4.,11)
    p[:,:,1]=np.arange(7)[:,None]*1.8-5
    p[:,:,2]=np.linspace(-.06,.64,11)
    r=np.tile(np.linspace(.032,.002,11),(7,1)).astype('f')
    c=np.zeros(len(p),'f')
    ids=np.array([0,2,4])
    xy=cam.project(p[ids])
    class Plane:
        def distance(self,s):
            return s[...,2],np.broadcast_to([0.,0.,1.],s.shape)
    return dict(cam=cam,p=p,r=r,c=c,ids=ids,xy=xy,px=1.,surface=Plane())


def test_anchors_emergence_and_independent_physical_controls():
    ctx=scene()
    p,r,c=(ctx[k] for k in ('p','r','c'))
    settings=np.broadcast_to([.6,-.27,.28,.08],ctx['xy'].shape[:2]+(4,))
    q,w,t=b.treat(ctx,settings)
    assert np.array_equal(p[:,0],q[:,0]) and np.array_equal(p[1::2],q[1::2])
    assert np.allclose(q[:,:,2],p[:,:,2],atol=1.e-6)
    diff=ctx['cam'].project(q[ctx['ids']])-ctx['xy']
    assert np.allclose(diff[:,-1],[.6,-.27],atol=.002)
    assert np.allclose(w[ctx['ids']],1.28*r[ctx['ids']])
    assert np.allclose(t[ctx['ids']],.08)
    assert [a.dtype for a in (q,w,t)]==[p.dtype,r.dtype,c.dtype]
    assert all(np.array_equal(i,j) for i,j in zip((p,r,c),b.treat(ctx,np.zeros_like(settings))))
    with pytest.raises(ValueError):
        b.treat(ctx,settings*400.)


def test_local_transport_preserves_training_split():
    y,x=np.mgrid[:60,:75]
    w=np.ones_like(y,dtype=float)
    w[::4]=0.
    rng=np.random.default_rng(7)
    grad=rng.normal(size=x.shape+(4,))*.06
    truth=np.array([.47,-.24,.24,.21])
    delta=grad@truth
    rows=b.estimate(grad,delta,w,4.6,.002)
    assert np.allclose(np.median(rows,axis=(0,1)),truth,atol=.04)
    delta[::4]=150.
    assert np.allclose(b.estimate(grad,delta,w,4.6,.002),rows)
    shift=b.pull(rows,np.array([[[12.,13.],[13.,14.]]]))
    assert shift.shape==(1,2,4) and np.allclose(shift,truth,atol=.06)


def test_uncertain_illuminated_pixels_cannot_cause_unbounded_movement():
    goal=np.ones((40,56))
    field=b.estimate(np.full((*goal.shape,4),.003),goal,np.ones_like(goal),2.,.01)
    assert np.max(np.abs(field))<=1.
    assert not np.any(b.estimate(np.zeros_like(field),goal,np.ones_like(goal),2.,.01))


def test_structure_scores_same_axis_and_excludes_unknown_pixels():
    y,x=np.mgrid[:81,:152]
    w=np.ones(x.shape,float)
    a=.25+.16*np.cos(.62*x-.43*y)
    wrong=.25+.16*np.cos(.43*x+.62*y)
    split=x<76
    held=(x//8+2*(y//7))%5==1
    ctx=dict(px=1.,photo=a,primary=w,held=held,parts=dict(a=w*split,b=w*(~split)))
    good=b.scores(ctx,a)
    bad=b.scores(ctx,wrong)
    mix=b.scores(ctx,np.where(held,wrong,a))
    assert good['fit']['structure']<1.e-8 and bad['fit']['structure']>.1
    assert mix['fit']==good['fit'] and mix['held']==bad['held']
    assert b.passes(bad,good) and not b.passes(bad,mix)
    assert b.choose([bad,mix,good])==1


def test_holdout_is_masked_in_all_optical_equations():
    y,x=np.mgrid[:62,:76]
    rng=np.random.default_rng(73)
    ctx=scene()
    ctx.update(held=(x//5+y//6)%4==1,primary=np.ones(x.shape),photo=rng.uniform(.12,.83,x.shape))
    sampled=rng.uniform(.14,.81,(8,*x.shape))
    settings=b.fields(ctx,sampled)
    sampled[:,ctx['held']]=.11
    ctx['photo'][ctx['held']]=.5
    assert np.array_equal(settings,b.fields(ctx,sampled))


def test_physical_guard_rejects_moved_roots_and_buried_tips():
    ctx=scene()
    p,r,t=(ctx[k].copy() for k in ('p','r','c'))
    p[0,5:,0]+=.019
    assert b.physics(ctx,p,r,t)['moved']==1
    p[0,0,1]=2.
    with pytest.raises(ValueError):
        b.physics(ctx,p,r,t)
    p[0,0]=ctx['p'][0,0]
    p[4,-1,2]=-.18
    with pytest.raises(ValueError):
        b.physics(ctx,p,r,t)
