import numpy as np
import pytest
from scripts.frame_section import roll,axis,inside,measure
from scripts.wire_profile import modes,field,loss,take,policy


def example(n=64):
    from scripts.bevel import ribbon
    t=np.arange(n)*2.*np.pi/n
    p=np.column_stack([24.*np.cos(t),21.*np.sin(t),1.6*np.cos(t)])
    r=.54+.04*np.sin(t)
    u=inside(p)
    v=np.cross(axis(p),u)
    a=np.arange(20)[None,:,None]*(2.*np.pi/20)
    wire=p[:,None]+r[:,None,None]*np.cos(a)*u[:,None]+.69*np.sin(a)*v[:,None]
    lip=ribbon(p,r,.47,.57)[0].reshape(n,13,3)
    return p,r,wire,lip


def test_zero_controls_identity_nested_lip_and_translation():
    p,r,w,l=example()
    params=np.zeros((len(p),4))
    a,b=roll(p,r,w,l,params)
    np.testing.assert_allclose(w,a,atol=1.e-6)
    np.testing.assert_allclose(l,b,atol=1.e-6)
    params[:,0]=.117
    a,b=roll(p,r,w,l,params)
    expected=.117*inside(p)
    np.testing.assert_allclose(a-w,np.broadcast_to(expected[:,None],w.shape),atol=1.e-6)
    np.testing.assert_allclose(b-l,np.broadcast_to(expected[:,None],l.shape),atol=1.e-6)
    assert measure(w,l,a,b)['safe']


def test_section_limits_and_tilt_does_not_slide_whole_wire():
    p,r,w,l=example()
    params=np.zeros((len(p),4))
    params[:,3]=.22
    a,b=roll(p,r,w,l,params)
    np.testing.assert_allclose(w,a)
    assert np.max(abs(b-l))>.06
    params[:,0]=1.8
    with pytest.raises(ValueError):
        roll(p,r,w,l,params)
    params[2,2]=np.nan
    with pytest.raises(ValueError):
        roll(p,r,w,l,params)


def test_fold_detected_for_angular_discontinuity():
    p,r,w,l=example()
    a=w.copy()
    a[0]=a[2]
    assert not measure(w,l,a,l)['safe']


def test_periodic_modes_wrap_and_gradient():
    t=modes(80,5)
    assert t.shape==(80,11)
    assert abs(np.linalg.norm(t[-1]-t[0])-np.linalg.norm(t[1]-t[0]))<1.e-6
    rng=np.random.default_rng(123)
    coeff=rng.standard_normal((11,4))*.1
    radius=np.array([.11,.17,.29,.23])
    value,back=field(coeff,t,radius)
    assert (abs(value)<=radius[None]).all()
    grad=rng.standard_normal(value.shape)
    probe=rng.standard_normal(coeff.shape)
    h=1.e-6
    a,b=[field(coeff+x*h*probe,t,radius)[0] for x in [1.,-1.]]
    assert np.isclose(np.sum((a-b)*grad)/(2*h),np.sum(back(grad)*probe))


def test_projection_loss_leaves_held_slots_out():
    rng=np.random.default_rng(27)
    t=modes(80,4)
    c=rng.normal(size=(9,4))*.083
    pack=dict(modes=t,diff=rng.normal(size=(80,43))*.17,J=rng.normal(size=(80,43,4))*.69,
        weight=np.ones((80,43)),penalty=.0012,limits=np.array([.11,.16,.29,.3]))
    pack['weight'][::4]=0.
    a,g=loss(c.ravel(),pack)
    pack['diff'][::4]+=20.
    assert np.isclose(loss(c.ravel(),pack)[0],a)
    for _ in range(5):
        p=rng.standard_normal(c.size)
        h=1.e-6
        a,b=(loss(c.ravel()+h*k*p,pack)[0] for k in (1,-1))
        assert np.isclose((a-b)/(2*h),g@p,rtol=1.e-5,atol=1.e-8)


def test_selection_is_train_only_and_held_rejects():
    def row(error,check,peak=.5):
        stats=dict(score=error,core=error,edge=peak,width=error,center=error)
        return dict(fit=stats,held=dict(stats,score=check),safe=True)
    items=[row(1.,1.),row(.86,.91),row(.81,1.06)]
    assert take(items)==2
    assert not policy(items[0],items[2])
    assert policy(items[0],items[1])


def test_section_scoring_separates_thickness_location_and_finish():
    from scripts.wire_profile import describe,score,fit,weights
    x=np.linspace(-10.,10.,81)
    n=160
    def signal(z,r,albedo):
        return np.repeat((.61-.55*np.exp(-((x-z)/r)**6)+albedo*np.exp(-((x-3.-z)/.8)**2))[None],n,0)
    target=signal(0.,1.96,.2)
    current=signal(.23,1.66,.13)
    truth=describe(target)
    shifted=score(truth,describe(current),np.ones(n),np.arange(n)%3==2)
    perfect=score(truth,truth,np.ones(n),np.arange(n)%3==2)
    assert perfect['held']['score']==0.
    assert shifted['fit']['center']>.17 and shifted['fit']['width']>.42
    assert shifted['fit']['edge']>.007 and shifted['fit']['core']>.001
    w=weights(truth)
    eps=.016
    deriv=(signal(.23+eps,1.66,.13)-signal(.23-eps,1.66,.13))/(2*eps)
    J=np.zeros((*current.shape,4))
    J[...,0]=deriv
    held=np.arange(n)%3==2
    result=fit(target,current,J,w,held)
    assert result['field'][:,0].mean()<-.038
    assert np.max(abs(result['field'][:,1:]))<1.e-8
    target[held]=.99
    np.testing.assert_allclose(result['field'],fit(target,current,J,w,held)['field'])


def test_insert_safety_rejects_detached_or_breached_frame():
    from scripts.wire_profile import physical
    from scripts import mount
    from unittest.mock import patch
    obj=dict(min_gap_mm=.021,crossings=0,negative_samples=0)
    with patch.object(mount,'connected',lambda joints:joints['contact']):
        surfaces={'Eyewire.L':obj,'Lens.R':obj}
        assert physical(dict(surfaces=surfaces,joints=dict(contact=True)))
        assert not physical(dict(surfaces=surfaces,joints=dict(contact=False)))
        for key,val in [('min_gap_mm',-.05),('negative_samples',3),('crossings',12)]:
            surfaces['Lens.R']=dict(obj,**{key:val})
            assert not physical(dict(surfaces=surfaces,joints=dict(contact=True)))


@pytest.mark.parametrize('previous',[None,{},dict(shafts={'power':1.3}),dict(coating={'roughness':.013})])
def test_frame_can_be_first_optical_component(tmp_path,monkeypatch,previous):
    """A rejected lens tweak leaves a legal path with no optical components."""
    from scripts import wire_profile
    record={'pass_held':True,'pick':1,'selected':{'shapes':[[.12,.034]]}}
    source={'stroma':dict(active={'depth':.018})}
    if previous is not None:
        source['optics']=dict(previous)
    cfg={'optical_scene':dict(detailed=source)}
    def check(parent,folder,view):
        folder.mkdir(parents=True)
        for name in ['selection','solution']:
            (folder/(name+'.json')).write_text('{}')
        return record
    monkeypatch.setattr(wire_profile,'check',check)
    wire_profile.proposal(tmp_path,tmp_path/'trial',cfg,{})
    config=cfg['optical_scene']['detailed']
    assert config['optics']==dict(previous or {},frame=record['selected'])
    assert config['stroma']['active']=={'depth':.018}
