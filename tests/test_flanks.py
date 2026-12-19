import numpy as np
import pytest
from scripts.flanks import irradiate,residual,beam_rank,select,grouped,conserve


def test_disk_visibility_and_geometric_spread_depend_on_target_direction():
    points=np.array([[0.,0.,.0],[.02,0.,0.],[.041,.0,.0],[.11,.0,.0]])
    dirs=np.array([[0.,0.,.8]])
    v=np.array([[1.,1.,1.,1.]])
    lit=irradiate(points,dirs,np.array([0.,0.,0.]),6.,v)
    assert lit.shape==(1,4)
    assert lit[0,0]>.99 and lit[0,0]>lit[0,1]>lit[0,2] and lit[0,-1]==0.
    v[0,0]=0.
    assert irradiate(points,dirs,np.zeros(3),6.,v)[0,0]==0.
    with pytest.raises(ValueError):
        irradiate(points,dirs,np.zeros(3),.0,v)


def test_inverted_shadow_and_uniform_bright_lamp_do_not_rank_high():
    u=np.linspace(-1.,1.,35)
    trough=np.exp(-((u-.11)/.22)**2)
    reference=np.tile(.56-.23*trough,(28,1))
    frame=np.tile(.55-.06*trough,(28,1))
    weight=np.ones_like(reference)
    weight[::3]=0.
    target=residual(reference,frame,weight)
    lamps=np.stack([reference,np.ones_like(reference),1.-reference])
    score=beam_rank(lamps,target,weight)
    assert score[0]>.68 and score[2]<0. and abs(score[1])<1.e-7
    reference[::3,3:28]=.0
    delta=residual(reference,frame,weight)
    np.testing.assert_allclose(delta[weight>0.],target[weight>0.])
    first=select(lamps,target,weight,2,.82)
    assert first[0]==0 and len(first)==1


def test_preserve_power_variable_of_existing_lamps():
    lamps=[dict(position=p,diameter=s,energy=e,color=[1.,.9,.8],target=[0.,-.2,.07])
           for p,s,e in [([.23,-.4,.47],.048,.1),([.15,-.41,.36],.031,.07),([-.13,-.73,.11],.519,.68)]]
    lamps.append(dict(position=None,energy=.72,color=[.98,.84,1.]))
    groups=grouped(lamps)
    assert sorted(sum(groups,[]))==list(range(len(lamps)))
    assert any(g==[3] for g in groups)
    fixed=np.ones((7,11,3))*.06
    response=np.random.default_rng(871).random((7,11,3,5))*.23
    raw=np.array([1.,1.,1.,.0,.0])
    true=fixed+np.einsum('hwci,i->hwc',response,raw)*.67
    ambient,table=conserve(fixed,response,raw,true)
    assert np.all(ambient>=0.) and np.all(table>=0.)
    np.testing.assert_allclose(ambient+np.einsum('hwci,i->hwc',table,raw),true,atol=1.e-6)
    np.testing.assert_allclose(table[:,:,:,3:],response[:,:,:,3:])


def test_oblique_transport_loss_has_analytic_gradient():
    from scripts.flanks import loss,unit_cut
    from scripts.spectral_balance import colour
    rng=np.random.default_rng(924)
    n,k=70,5
    nr,nq=13,35
    j=nr*nq+n
    target=.5+rng.uniform(-.26,.34,(j,3))
    support=rng.uniform(.1,1.,(nr,nq))
    u=np.linspace(-1.,1.,nq)
    data=dict(field=rng.uniform(0.,.116,(j,3,k)),fixed=np.full((j,3),.03),
              reference=target,points=np.ones(n)/n,lab=colour(target[:n])[0],
              patch=np.arange(n)//6,arc_weight=support,u=u,
              lines=unit_cut(u,support,np.arange(nr)%2,2),
              initial=np.array([1.,1.,1.,0.,0.]),exposure=.11,gamma=.73)
    theta=rng.uniform(-.6,.6,(k,4))
    theta[:,0]=rng.uniform(.15,1.27,k)
    cap=.54
    c,g=loss(theta.ravel(),data,cap)
    for _ in range(8):
        d=rng.normal(size=theta.size)
        dt=1.e-6
        a,b=[loss(theta.ravel()+s*dt*d,data,cap)[0] for s in [1.,-1.]]
        np.testing.assert_allclose((a-b)/(2*dt),g@d,rtol=2.e-5,atol=1.e-9)


def test_cut_is_local_symmetric_and_invariant_to_uniform_offset():
    from scripts.flanks import unit_cut
    u=np.linspace(-1.,1.,35)
    w=np.ones((7,35))
    w[2]*=0.
    idx=np.array([0,0,0,1,1,1,1])
    rows=unit_cut(u,w,idx,2)
    assert rows.shape==(2,7,35)
    assert np.max(abs(rows[:,2]))==0.
    assert np.max(abs(rows[0,idx==1]))==0.
    np.testing.assert_allclose(rows.sum((1,2)),0.,atol=1.e-8)
    values=np.ones_like(w)*.53
    values[:,abs(u)<.29]-=.27
    np.testing.assert_allclose(np.sum(rows*values,(1,2)),.27)


def test_candidate_must_keep_independent_contrast_and_colour():
    from scripts.flanks import pick
    start=dict(dark=[38.,43.],error=19.,absolute=.023,shadow=.14,broad=.028,lab=3.21,clip=.0002,chroma=.013)
    a=dict(start,dark=[42.,44.],error=17.,shadow=.13,lab=3.19)
    b=dict(a,shadow=.09,dark=[56.,36.],error=11.)
    c=dict(a,error=14.,lab=3.89)
    assert pick(start,[a,b,c])==0
    assert pick(start,[b,c]) is None


def test_source_exposure_selects_conservative_levels_and_keeps_baseline():
    from scripts.flanks import bracket
    base=dict(color=[.83,.72,1.],position=[.43,-.18,.18],target=[0,-.097,.023],diameter=.18,energy=2.)
    emit=dict(color=[1.]*3,position=[.11,-.35,.42],target=[.1,-.094,.032],diameter=.17,energy=.034)
    job=dict(original=[base],emitters=[emit],blocks=[[0]])
    gain=np.array([[.89,1.,1.08],[.6,.62,.68]])
    angles=[.39,.73,1.11]
    curves=bracket(job,gain,angles)
    assert len(curves)==1+len(angles)
    assert len(curves[0])==1 and len(curves[-1])==2
    for i,amount in enumerate(angles):
        for j in [0,1]:
            p=curves[i+1][j]
            actual=np.array(p['color'])*p['energy']
            target=[base,emit][j]
            rgb=np.array(target['color'])*target['energy']
            start=1.-j
            np.testing.assert_allclose(actual,rgb*(start+amount*(gain[j]-start)))


def test_final_camera_uses_both_held_bands_and_preserves_eye_appearance():
    from scripts.flanks import confirmed
    base=dict(error=20.,dark=[38.,43.],shadow=.12,broad=.032,absolute=.043,chroma=.013,clip=.0001,lab=3.24)
    good=dict(base,error=17.,shadow=.116,dark=[41.,45.])
    info=dict(dino=np.array([.06,.059]),regional=np.array([[.061,.063],[.062,.061]]),
         delta_e=np.array([[7.5,3.14],[7.4,3.16]]),aligned=[.896,.898])
    assert confirmed(base,good,info)
    assert not confirmed(base,dict(good,dark=[32.,49.]),info)
    assert not confirmed(base,good,dict(info,regional=np.array([[.061,.063],[.077,.059]])))


def test_a_failed_hip_series_gets_a_fresh_same_device_control():
    from scripts.flanks import mismatched
    assert mismatched([dict(device='GPU')]*7)==[]
    assert mismatched([dict(device='GPU')]*3+[dict(device='CPU')]*4)==[0,1,2]
    assert mismatched([dict(device='GPU'),dict(device='CPU'),dict(device='GPU')])==[0,2]
    with pytest.raises(ValueError):
        mismatched([dict(device='unknown')])
