import numpy as np
import pytest
from scripts import labial_light as ll


def test_skin_probes_are_energy_bounded_and_isolate_all_eight_channels():
    code=np.asarray(ll.schedule())
    assert code.shape==(18,8)
    np.testing.assert_allclose(code[0],np.ones(8))
    assert np.all((code>.4)&(code<1.6))
    np.testing.assert_allclose(code[1:9]+code[9:17],2.)
    assert (np.ptp(code[1:17],axis=0)>0.).all()
    rng=np.random.default_rng(11)
    deriv=.011*rng.normal(size=(34,20,3,8))
    bank=np.array([.57+deriv@(row-1.) for row in code])
    np.testing.assert_allclose(ll.differentiate(bank),deriv,atol=1.e-6)
    with pytest.raises(ValueError):
        ll.differentiate(bank[:-2])


def test_chart_measurements_cannot_transfer_red_pigment_across_the_gap():
    area,coord,side=ll.chart(np.float32([24,24,24,24,24,24]),np.float32([39,51,63,65,76,91]),
                             np.full(6,41.),np.full(6,64.),np.full(6,86.),1.,24.,30.)
    assert area[1]>.96 and area[4]>.96 and area[2]==area[3]==0.
    assert np.all(np.diff(coord)>0.)
    assert side[1]*side[4]<0.
    assert area[0]<area[1] and area[-1]<area[4]


def test_texture_modification_keeps_lip_skin_and_scalar_channels_distinct():
    rgb=np.full((8,3),.29,'f')
    scalar=rgb[:,0]
    d=np.array([[.095,.13,-.072,.061,.29,.098,-.28,-.177]]*3)
    ids=np.array([1,4,7])
    expected=ll.amend('albedo',rgb,ids,d)
    assert np.all(expected[ids,0]>rgb[ids,0]) and np.all(expected[ids,2]<rgb[ids,2])
    np.testing.assert_array_equal(expected[[0,2,3]],rgb[[0,2,3]])
    film=ll.amend('film',rgb,ids,d)
    np.testing.assert_allclose(film[ids,0],.29*.72,rtol=1.e-5)
    np.testing.assert_allclose(film[ids,1],.29*1.29,rtol=1.e-5)
    np.testing.assert_allclose(film[ids,2],.29)
    assert ll.amend('pores',scalar,ids,d)[1]<scalar[1]


def test_recover_opposite_response_on_closed_lips_without_using_validation_strips():
    h,w=106,134
    y,x=np.mgrid[:h,:w]
    roll,axis,side=ll.chart(x,y,np.full_like(x,11),np.full_like(x,50),np.full_like(x,94),1.,67.,62.)
    rng=np.random.default_rng(132)
    jac=.004*rng.normal(size=(h,w,3,8))
    jac[:,:,:,:3]+=np.eye(3)*.26
    rgb=np.ones((h,w,3),'f')*.43+.017*np.sin(x[:,:,None])
    frames=np.stack([rgb+jac@(f-1.) for f in np.array(ll.schedule())]).astype('f')
    goal=rgb+np.float32([.014,.013,.012])*side[:,:,None]
    chart={'roll':roll,'axis':axis,'side':side,'px':1.,'visibility':roll}
    field,info=ll.fitting(frames,goal,chart)
    assert field.shape==(h,w,8)
    valid=roll>.7
    assert np.mean(field[valid&(side<0),0])<-.021
    assert np.mean(field[valid&(side>0),0])>.021
    assert np.max(abs(field[roll==0.]))<1.e-6
    assert info['after']['held']<.8*info['before']['held']
    hidden=ll.heldout(roll.shape,1.)
    goal[hidden]=.37
    other,_=ll.fitting(frames,goal,chart)
    np.testing.assert_allclose(field,other,atol=1.e-7)


def test_new_lip_render_must_agree_with_colour_and_contact_profile():
    old=dict(fit=1.,held=1.,upper=1.,lower=1.)
    new=dict(fit=.96,held=.92,upper=.92,lower=1.01)
    assert ll.approve(old,new,[2.7,2.67],[.026,.025])
    assert not ll.approve(old,new,[2.7,2.8],[.026,.025])
    assert not ll.approve(old,new,[2.7,2.67],[.026,.035])
    assert not ll.approve(old,dict(new,held=1.),[2.7,2.67],[.026,.025])
