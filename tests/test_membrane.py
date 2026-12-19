import numpy as np
import pytest
from scripts.membrane import sheet, training, scores, predict, lattice, bounded_tone, decide


def test_lip_chart_has_a_separate_coordinate_for_each_tissue():
    y,x=np.ogrid[:84,:150]
    upper=17.+x*.05
    seam=34.+x*.039
    lower=61.+x*.07
    height,area=sheet(y,x,upper,seam,lower,1.,72.,59.)
    assert height.shape==(84,150)
    assert np.all(np.diff(height[:,30:105],axis=0)>0.)
    assert area[35,61]<.01
    assert area[27,78]>.71 and area[47,87]>.72


def test_opacity_and_contact_bound_observations():
    a=np.ones((94,120),'f')
    front=a.copy()
    front[35:45,20:80]=.06
    visibility=front.copy()
    coverage=front.copy()
    coverage[45:59,20:54]=.08
    train,check,apply=training(a,front,visibility,coverage,1.,8)
    assert abs(train*check).max()==0.
    assert train[38,56]==check[38,56]==0.
    assert apply[50,25]<.12 and apply[21,68]>.79
    assert train.sum()>check.sum()>60


def test_affine_chart_operator_preserves_constant_and_finite_gradients():
    y,x=np.mgrid[:65,:85]
    v=(y+np.sin(.2*x)*3.4)/5.
    A=lattice(x/7.1,v)
    assert np.allclose(A@np.ones(A.shape[1]),1.)
    h=np.arange(A.shape[1])%int(1+np.ceil((x/7.1).max()))
    assert np.allclose(A@h,(x/7.1).ravel())


def test_same_exposure_prediction_uses_the_vector_on_each_ray():
    h,w=8,12
    jac=np.zeros((h,w,3,8))
    jac[:,:,2,4]=.32
    fields=np.zeros((h,w,8))
    fields[:4,:,4]=1.
    guess=predict(np.zeros((h,w,3)),jac,fields)
    assert np.max(guess[:,:,0])==0. and np.min(guess[:4,:,2])==.32
    assert np.max(guess[4:])==0.


def test_tone_bound_keeps_chroma_and_attenuates_darkening():
    colors=np.full((19,12,8),.46)
    bounded=bounded_tone(colors,.43,.08)
    assert bounded[:,:,:3].max()<.096 and np.min(bounded[:,:,3:])==.46
    colors[:,:,1]=-.41
    tone=bounded_tone(colors,.43,.08)
    assert tone[0,0,1]<-.1 and tone[0,0,0]>.05


def test_edge_guard_and_chroma_validation_are_both_required():
    src=np.zeros((28,42,3),'f')
    src[12:]=.57
    one=src*.87
    two=src*.948
    weight=np.ones(src.shape[:2],'f')
    a,b=[scores(src,v,weight,1.) for v in (one,two)]
    assert decide(a,b)
    b['edge']=a['edge']+.033
    assert not decide(a,b)
