import numpy as np
import pytest
from scripts import tuft_tone as a


def test_registered_pigment_is_zero_near_lip_and_distant_beard():
    points=np.array([[0.,11],[0,35.],[0,52.],[0,75.],[0,99.],[-120.,55]])
    w,b=a.s.mixture(points,a.OPT)
    support=a.volume(w,b)
    assert np.all(support>=0) and np.all(support<=w)
    assert support[1]>.8 and support[2]>.83 and max(support[[0,4,5]])<.02
    with pytest.raises(ValueError):
        a.volume(w,b[:,:-2])


def test_no_fold_leakage_in_fitted_tone_or_in_radius_estimation():
    y,x=np.mgrid[-20:126,-113:113]
    xy=np.stack([x,y],-1)
    a0=np.full((*x.shape,3),.36)
    probes=a.OPT['probes']
    contrasts=np.asarray([[-.066,-.034,-.03],[-.002,-.033,-.04],[.041,.03,.01]])
    images=np.array([a0+np.dot(k,contrasts) for k in probes])
    test=a.t.split(xy)
    goal=a0+.51*contrasts[0]+.36*contrasts[1]+.83*contrasts[2]
    x1,score=a.estimate(goal,images,xy,1.,.83)
    goal[test]=0.
    images[:,test]=.82
    x2,again=a.estimate(goal,images,xy,1.,.83)
    assert np.array_equal(x1,x2) and again==score
    assert score['predicted']<score['initial'] and np.all(x1>=0) and np.max(x1)<1.19


def test_serious_edge_damage_or_removed_root_cannot_be_promoted():
    p=np.ones((6,7,3),dtype='f')
    r=np.full((6,7),.05,dtype='f')
    z=r.copy()
    z[1:3,1:]*=.56
    assert a.check_changes(p,r,p,z)['narrowed']==2
    for width in (r*1.12,r*.14,r):
        with pytest.raises(ValueError):
            a.check_changes(p,r,p,width)
    with pytest.raises(ValueError):
        a.check_changes(p,r,p+.01,z)


def test_nonlinear_screen_requires_unique_calibration_and_validation_seeds():
    seeds={key:a.OPT[key] for key in a.FRAMES}
    print_set={k:{'trials':[1,2], 'seed':q['seed'],'samples':q['samples'],
                  'resolution':[3071,4096] if 'edge' in q else [1280,1707]} for k,q in seeds.items()}
    a.check_series(print_set)
    for k,v in [('seed',seeds['measurement']['seed']),('samples',1),('resolution',[1280,1707])]:
        bad=dict(print_set)
        bad['large']=dict(bad['large'],**{k:v})
        with pytest.raises(ValueError):
            a.check_series(bad)


def test_no_unconfirmed_hair_can_be_released():
    positives=dict(qualified=True)
    assert a.releasable(positives,dict(passed=True),True,True)
    for flags in [(False,True,True,True),(True,False,True,True),(True,True,False,True),(True,True,True,False)]:
        x,y,z,h=flags
        assert not a.releasable(dict(qualified=x),dict(passed=y),z,h)
