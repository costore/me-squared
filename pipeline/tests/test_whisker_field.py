import numpy as np
import pytest
from scipy.sparse import eye
from scripts.whisker_field import territories, target_dose, estimate, assemble, select


def test_follow_both_alae_but_keep_the_nostril_lumen_and_vermilion_clear():
    mouth=[[0,90],[30,80],[50,86],[70,80],[100,97]]
    nose=[[10,12],[6,22],[20,35],[50,45],[73,41],[93,26],[89,17]]
    t=territories((112,108),mouth,nose,0.69)
    assert t['bridge'][16,35]==0.
    assert t['bridge'][53,30]>.6
    assert t['bridge'][40,50]==0.
    assert t['bridge'][91,56]==0.
    assert t['bow'][78,27]>.52
    assert t['bow'][82,27]==0.
    assert all(np.all((v>=0.)&(v<=1.)) for v in t.values())


def test_shadow_or_holdout_cannot_generate_a_shaft():
    x=np.full((60,80),.53,'f')
    source=x.copy()
    mask=x*0.+1.
    mask[:,30:40]=0
    source[:,30:40]=.021
    change=target_dose(x,x,source,mask,1.)
    assert np.max(abs(change))<.0001
    source[20:26,55:58]=.23
    assert target_dose(x,x,source,mask,1.)[23,55]>.19


def test_bounded_per_follicle_inference_recovers_hidden_fibres():
    h,w=25,28
    wanted=np.zeros((h,w))
    wanted[8:15,13:20]=.66
    valid=np.ones_like(wanted)
    valid[:,23:]=0.
    wanted[:,23:]=3.
    prior=np.zeros(w*h)
    coeff,rec=estimate(eye(h*w,format='csr'),prior,np.ones_like(prior),
                   wanted,valid,.26,.002,92)
    actual=coeff.reshape(h,w)
    assert np.min(actual)>=0. and np.max(actual)<=1.
    assert .45<actual[12,16]<.77
    assert actual[:,25:].max()<.01
    assert rec['post']<rec['initial']*.19


def test_transfer_preserves_the_original_colour_attribute_and_floors():
    a=np.arange(5*4*3,dtype='f').reshape(5,4,3)
    r=np.full((5,4),.04,'f')
    z=np.array([.43,.001,.71])
    p,t,c=assemble(a,r,z,np.array([.84,1.,.7,.84,.02]),.81,.19)
    assert p.shape==(4,4,3)
    assert (p==a[:4]).all() and np.array_equal(c,np.r_[z,0.])
    assert t[0,0]>.033 and t[-1,0]<.04
    with pytest.raises(ValueError):
        assemble(a,r,z,np.array([.96,1.,.83,.3]),.65,.29)


def test_contact_gate_does_not_choose_a_lower_error_with_floating_roots():
    rows=[dict(train={'loss':v},safe=k!=2,index=k) for k,v in enumerate([.9,.81,.61,.85])]
    assert select(rows)==1


def test_existing_pale_shafts_are_transferred_with_the_indexed_population():
    from scripts.whisker_field import pad_legacy
    pale=np.array([.03,.0,.965,.045],'f')
    assert np.allclose(pad_legacy(pale,8),np.r_[pale,np.zeros(4)])
    with pytest.raises(ValueError):
        pad_legacy(pale,3)
