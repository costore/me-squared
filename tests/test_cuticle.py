import numpy as np
import pytest
from scripts import cuticle as model


def test_response_fit_is_a_local_convex_combination():
    rng=np.random.default_rng(19)
    size=[146,87]
    x=rng.uniform([0.,0.],size,size=(800,2))
    level=np.clip((x[:,0]-17.)/110.,0.,1.)
    a=rng.normal(0.,.062,size=(800,4))
    b=rng.normal(0.,.087,size=(800,4))
    goal=b*level[:,None]+a*(1.-level[:,None])
    response=np.stack([a,b],axis=2)
    use=np.arange(len(x))%6>0
    ctl,record=model.coefficients(size,x[use],response[use],goal[use],np.ones(use.sum()),
                               15.,model.OPT)
    val=model.weights(x,size,15.,ctl)
    assert np.all(val>=0.) and val.sum(1).max()<=1.000001
    pred=np.einsum('ik,ijk->ij',val,response)
    err=np.abs(pred-goal)[~use].mean()
    assert err<.011 and record['loss_final']<record['loss_initial']
    zero,info=model.coefficients(size,x,response,np.zeros_like(goal),np.ones(len(x)),15.,model.OPT)
    assert np.allclose(zero,0.,atol=.002)


def test_changes_leave_the_follicle_and_tips_locked_and_hold_off_image_hair():
    p=np.arange(4*11*3).reshape(4,11,3)*.004
    r=np.linspace(.051,.022,11)[None]*np.ones((4,1))
    mask=np.array([1.,1.,0.,1.])
    pale=np.array([.82,.05,0.,0.],float)
    base=(p,r,pale)
    for setting in model.OPT['controls']:
        q,g,t=model.style(base,mask,np.ones(4),np.ones(4),setting)
        assert np.allclose(q[:,:4],p[:,:4])
        assert np.allclose(g[:,:4],r[:,:4])
        assert np.allclose(q[:,-1],p[:,-1])
        assert np.allclose(g[2],r[2]) and np.allclose(t[2],pale[2])
        assert g.min()>0. and t.min()>=0. and t.max()<=1.


def test_cannot_extrapolate_or_change_fibre_count():
    a=np.ones((4,11,3))*.1
    b=(a,a[:,:,0]*.13,a[:,0,0])
    p,r,f=model.combine(b,[b,b],np.full((4,2),.31))
    assert np.allclose(a,p) and r.shape==a.shape[:2]
    with pytest.raises(ValueError):
        model.combine(b,[b,b],np.full((4,2),.62))


def test_detection_rewards_matching_hair_power_and_rgb():
    t=np.linspace(0.,2.*np.pi,91)
    ref=np.tile(.35+.09*np.sin(t*6),(59,1))
    ref=np.repeat(ref[:,:,None],3,axis=2).astype('f')
    u=model.channels(ref,1.)
    v=model.channels(ref.mean(1,keepdims=True)*np.ones_like(ref),1.)
    assert u.shape[:2]==(59,91) and u.shape[2]>=6
    assert np.abs(v-u).mean()>.018


def test_measured_perturbation_shape_lands_on_the_same_rgb_pixels():
    from scripts.cuticle import channels
    ref=np.zeros((13,25,3),'f')
    ref[6,7]=.77
    z=channels(ref,1.).reshape(13*25,-1)
    assert z[25*6+7,:3].min()>.4
    assert np.all(z[25*6+8,:3]==0.)


def test_contact_sculpt_and_cuticle_precede_light_selection():
    from scripts.pipeline import plan
    table={s.label:s for s in plan()}
    names=list(table)
    assert names.index('ear_hook')<names.index('stubble')<names.index('ostia')<names.index('whisker_response')<names.index('studio')
    assert {'cuticle.json','cuticle.py','probe_groom.py'}<={p.name for p in table['whisker_response'].files}
    assert {'ostia.json','ostia.py','surface_atlas.py'}<={p.name for p in table['ostia'].files}
