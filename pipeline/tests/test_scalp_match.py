import numpy as np
from scripts.scalp_match import separate,cost,choose,adjust


def test_unseen_texture_does_not_enter_reference_pyramid():
    x=np.random.default_rng(72).random((87,100,3)).astype('f')
    y=x.copy()
    keep=np.ones(x.shape[:2],bool)
    keep[22:39,9:23]=False
    y[~keep]=8.
    np.testing.assert_allclose(separate(x,keep,1.),separate(y,keep,1.))
    np.testing.assert_allclose(separate(x,keep,1.)[keep],x[keep])


def test_dark_trim_competes_with_loss_of_perceptual_structure():
    def result(score,distance,color,safer=True):
        pair=dict(score=score,profile=score,shift=score,edge=score,orientation=score)
        return dict(fit=pair,held=pair,distance=distance,color=color,safe=safer)
    ref=result(.243,.061,11.)
    weak=result(.169,.076,11.27)
    better=result(.186,.058,10.96)
    assert cost(ref,better)<cost(ref,weak)
    assert choose([ref,weak,better,result(.17,.052,10.,False)])==2
    better['held']=weak['held']=dict(score=.19)
    assert choose([ref,weak,better])==2


def test_bounded_taper_changes_only_visible_scalp_and_does_not_add_false_silver():
    p=np.broadcast_to(np.arange(6)[None,:,None],(8,6,3)).copy().astype(float)
    q=p*.926
    r=np.ones((8,6))*.032
    c=np.arange(8)*.13
    visible=np.linspace(0.,1.,8)
    base=(p,r,c)
    target=(q,r*.75,np.minimum(c+.09,1.))
    rev,diam,tint=adjust(base,target,visible,[.861,.71,.0,.0,.0])
    assert np.allclose(tint,c) and np.allclose(rev[:,0],p[:,0])
    assert np.allclose(diam[0],r[0]) and diam[-1,0]<r[-1,0]
    rev,diam,tint=adjust(base,target,visible,[.83,.74,.8,.0,.17])
    assert tint.min()>=0. and tint.max()<=1. and np.allclose(rev[0],p[0])


def test_feature_selection_cannot_override_measured_evidence():
    from scripts.scalp_match import admissible
    initial=dict(score=.245,profile=.056,edge=.093,shift=.017,orientation=.008)
    revised=dict(score=.192,profile=.044,edge=.081,shift=.009,orientation=.007)
    base=dict(fit=initial,held=initial,distance=.052,color=11.,safe=True)
    fit=dict(fit=revised,held=revised,distance=.0525,color=11.,safe=True)
    assert admissible(base,fit)
    assert not admissible(base,dict(fit,distance=.058))
    assert not admissible(base,dict(fit,held=initial))
    assert not admissible(base,dict(fit,color=11.41))
