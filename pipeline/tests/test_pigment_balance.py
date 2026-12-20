import numpy as np
import pytest
from scripts import pigment_balance as pb


def controls():
    before=dict(fit=.0199,held=.0212,chroma=.01160,studio=.0229,detail=.01308)
    base=dict(fit=.01760,held=.0195,chroma=.01163,studio=.02293,detail=.01305)
    proposed=dict(fit=.01778,held=.01953,chroma=.01079,studio=.02144,detail=.01302)
    return before,base,proposed


def test_controller_only_trades_small_training_differences_for_meaningful_relighting_changes():
    before,base,new=controls()
    assert pb.choose([base,new,before,dict(new,fit=.01861)],before)==1
    assert pb.choose([base,dict(new,held=.99,detail=1.35),before],before)==1
    assert pb.choose([base,dict(base,studio=.02292),dict(new,fit=.021)],before)==0


def test_rejected_broad_pigment_change_cannot_regress_the_observed_colour_or_fine_detail():
    before,base,new=controls()
    assert pb.approve(before,base,new)
    for entry in [dict(held=.0201),dict(fit=.0183),dict(detail=.01337),
                  dict(studio=.02285),dict(chroma=.01159)]:
        assert not pb.approve(before,base,dict(new,**entry))


def test_error_model_reuses_the_rendered_difference_without_double_counting_the_last_edit():
    rng=np.random.default_rng(719)
    initial=rng.uniform(.14,.39,(17,11,3))
    response=rng.uniform(-.21,.18,(*initial.shape,8))
    field=rng.uniform(-.1,.1,(*initial.shape[:2],8))
    predicted=np.einsum('hwck,hwk->hwc',response,field)
    real=initial+predicted*.92
    baseline,j=pb.updated(initial,real,response,field)
    np.testing.assert_allclose(baseline+np.einsum('hwck,hwk->hwc',j,field),real,atol=1.e-6)
    clean,j=pb.updated(initial,initial,response,field*0.)
    np.testing.assert_allclose(clean,initial)
    np.testing.assert_allclose(j,response)
    with pytest.raises(ValueError):
        pb.updated(initial,real*float('nan'),response,field)


def test_projection_never_uses_the_photo_in_reserved_image_blocks():
    rng=np.random.default_rng(7191)
    goal=rng.uniform(.24,.86,(32,34,3)).astype('f')
    data=np.full_like(goal,.51)
    y,x=np.indices(data.shape[:2])
    held=x%4==0
    w=np.ones_like(x,'f')
    cost=pb.rank(goal,data,data,data,w,held,.48)
    goal[held]=data[held]
    after=pb.rank(goal,data,data,data,w,held,.48)
    assert after['fit']==pytest.approx(cost['fit'])
    assert not any(k in after for k in ['held','detail'])


def test_interpolation_preserves_calibrated_guard_and_excludes_the_entire_occluded_domain():
    h,w=49,62
    visible=np.ones((h,w),'f')
    visible[:5]=0.
    accepted=np.zeros((h,w,8),'f')
    candidate=np.full_like(accepted,.63)
    field=pb.apply(accepted,candidate,visible,.85)
    assert not np.any(field[:5])
    assert np.all(field<=pb.OPT['max_delta']+1.e-6)
    assert np.all(abs(field[7:,0,0])<.11)
    with pytest.raises(ValueError):
        pb.apply(accepted,candidate,visible,-.1)


def test_bound_information_compares_original_and_measured_version_together():
    a,b,c=controls()
    assert pb.pass_pair([a,b,c],[a,b,c])
    assert not pb.pass_pair([a,b,c],[a,b,dict(c,held=.022)])
    assert not pb.pass_pair([a,b,c],[a,b,dict(c,detail=.017)])
    assert not pb.pass_pair([a,b,c],[a,b,dict(c,fit=.022)])
