import numpy as np
import pytest
from scripts.lid_sweep import gesture,measure,motion,select,OPT


def example():
    t=np.linspace(0.,1.,17)
    p=np.zeros((36,len(t),3),'f')
    p[:,:,0]=np.linspace(-22.,-42.,len(p))[:,None]
    p[:,:,1]=-.8*t-.2*t**2
    p[:,:,2]=2.6*t
    w=np.broadcast_to(.018*(1.001-t**1.7),p.shape[:2]).astype('f')
    return p,w


def test_secondary_lash_gesture_preserves_all_follicles_and_does_not_move_the_exit():
    p,r=example()
    a,b=gesture(p,r,np.random.default_rng(431),OPT['rows'][2])
    np.testing.assert_allclose(a[:,:3],p[:,:3],atol=1.e-6)
    np.testing.assert_allclose(b[:,0],r[:,0],atol=1.e-6)
    assert measure(a)['median_turn']>measure(p)['median_turn']+.035
    assert np.ptp(a[:,-1,0]-p[:,-1,0])>.3
    assert np.std(a[:,-1,1])>.10
    assert np.min(b)>0 and np.max(b)<=r.max()
    chord=np.linalg.norm(np.diff(a,axis=1),axis=-1)
    assert chord.max()<.3 and chord.min()>.05


def test_lash_motion_is_seeded_and_zero_is_the_unchanged_control():
    p,r=example()
    start=np.tile(p,(4,1,1))
    width=np.tile(r,(4,1))
    sizes=dict(lash_upper=36,lash_lower=36)
    a,b=motion(start,width,OPT,0,sizes)
    np.testing.assert_array_equal(a,start)
    np.testing.assert_array_equal(b,width)
    a,b=motion(start,width,OPT,2,sizes)
    c,d=motion(start,width,OPT,2,sizes)
    np.testing.assert_array_equal(a,c)
    np.testing.assert_array_equal(b,d)
    for k in [0,72]:
        np.testing.assert_array_equal(a[k:k+36],start[k:k+36])
        assert not np.allclose(a[k+36:k+72],start[k+36:k+72])
    with pytest.raises(ValueError):
        motion(start[1:],width[1:],OPT,2,sizes)


def test_measured_profile_guard_can_reject_every_proposal():
    def row(a=.04,b=.039,c=False,d=.86,e=.14):
        return dict(train=a,held=b,collision=c,ratio=d,spread=e)
    initial=row()
    faulty=[initial,row(.030,.034,True,1.47),row(.031,.061,False,1.63),row(.034,.036,False,3.2)]
    assert select(faulty,OPT)==0
    assert select(faulty+[row(.039,.039,False,1.5,.27)],OPT)==4
