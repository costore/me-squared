import numpy as np
import pytest
from scripts import facial_fibres as f
from scripts.common import read


def fixture():
    p=np.zeros((4,5,3),'f')
    p[...,1]=np.arange(5.)
    r=np.full((4,5),.030,'f')
    c=np.arange(4,dtype='f')/4.
    return p,r,c


def test_capture_changes_only_active_calibres():
    p,r,c=fixture()
    m=f.dose(p,r,c,np.array([0,3]),[.13,.20])
    np.testing.assert_allclose(m[1][[0,3]],r[[0,3]]*.13)
    np.testing.assert_allclose(m[2][[1,2]],c[[1,2]])
    assert np.array_equal(m[0],p)
    with pytest.raises(ValueError):
        f.dose(p,r,c,np.array([1]),[-1.,0.])


def test_immutable_trial_file_and_fixed_roots(tmp_path,monkeypatch):
    monkeypatch.setattr(f,'CP',tmp_path)
    p,r,c=fixture()
    args=(tmp_path/'paths',4,'beard')
    brief=f.store(*args,p,r,c,p[:,0],{'controls':[1.]})
    assert brief==f.store(*args,p,r,c,p[:,0],{'controls':[1.]})
    with pytest.raises(ValueError):
        f.store(*args,p,r*1.04,c,p[:,0],{'controls':[1.]})
    with pytest.raises(ValueError):
        f.store(tmp_path,6,'brows',p+.01,r,c,p[:,0],{'controls':[1.]})


def test_spatial_split_brow_does_not_leak_into_fit():
    w=np.ones((40,92))
    mask=f.split(w,.94)
    assert .09<mask.mean()<.38
    rng=np.random.default_rng(192)
    base=rng.uniform(.18,.61,w.shape)
    im=rng.uniform(.15,.6,w.shape)
    a=f.errors(dict(photo=base,primary=w,held=mask,px=.94),im)
    base[mask]+=.21
    b=f.errors(dict(photo=base,primary=w,held=mask,px=.94),im)
    assert a['fit']==b['fit'] and a['held']!=b['held']


def test_source_is_bound_to_every_geometry_and_solution(tmp_path,monkeypatch):
    p,r,c=fixture()
    monkeypatch.setattr(f,'CP',tmp_path)
    lab=tmp_path/'paths'
    ctx=dict(key='beard',p=p,r=r,c=c,ids=np.array([1,3]),roots=p[:,0])
    entries=f.controls(ctx,lab)
    assert len(entries)==len(f.OPT['probes'])
    assert not any(entries[0]['info']['controls'])
    with np.load(tmp_path/entries[0]['file']) as z:
        for name,a in [('p',p),('r',r),('c',c)]:
            np.testing.assert_array_equal(z[name],a)
    assert all(t['key']=='beard' for t in entries)


def test_training_choice_ignores_validation_until_decided():
    def stats(a):
        return dict(energy=a,loss=a,detail=a,texture=a,shade=a,tone=a)
    rows=[dict(fit=stats(a),held=stats(b)) for a,b in [(1.,1.),(.82,.77),(.75,1.1),(.95,.92)]]
    assert f.propose(rows)==2
    assert not f.better(rows[0],rows[2])
    assert f.better(rows[0],rows[1])


def test_calibrated_response_predicts_unseen_settings_and_does_not_read_photo():
    from scripts import strand_balance as b
    p=np.array([[[1.,y],[18.,y]] for y in np.arange(1.,19.,1.)])
    d=np.full((len(p),2),.36)
    g=b.quadrature(p,d)
    t=b.extinction(g,np.zeros((len(p),2)),(20,20))
    obs=np.stack([.43+b.prediction(t,.34,.69,dose) for dose in b.OPT['probes']])
    ctx=dict(xy=p,d=d,px=1.,ids=np.arange(len(p)),key='beard',primary=np.ones((20,20)),
             photo=np.full((20,20),.39),held=np.indices((20,20))[0]%4==1)
    model,stats=f.calibration(ctx,obs)
    assert stats['reduction']>.90 and stats['coverage']>.50
    assert np.all(model['weight'][ctx['held']]==0.)
    assert np.all(model['weight'][~ctx['held']]>=0.)
    with pytest.raises(f.Weak):
        f.calibration(ctx,obs*0.)


def test_cannot_publish_unverified_variant(tmp_path):
    from scripts.common import write
    lab=tmp_path/'logs'
    write(lab/'decision.json',dict(key='beard',selected=1,verified=False))
    with pytest.raises(f.Weak):
        f.approved(lab,'beard')
    first=dict(energy=1.,loss=1.,detail=1.,texture=1.,shade=1.,tone=1.)
    new={k:v*.81 for k,v in first.items()}
    proof=dict(records=[dict(fit=first,held=first),dict(fit=new,held=new)],backend='CPU')
    write(lab/'solution.json',dict(treatments=[dict(key='beard',sha='abc'),dict(key='beard',sha='def')]))
    write(lab/'decision.json',dict(key='beard',selected=1,verified=True,first=True,initial=proof,followup=proof))
    assert f.approved(lab,'beard')['sha']=='def'
    with pytest.raises(ValueError):
        f.approved(lab,'brows')


def test_training_rejection_of_bad_texture_does_not_hide_other_proposals():
    a=dict(energy=.2,loss=.2,detail=.2,tone=.2,texture=.1)
    b=dict(a,energy=.13,texture=.13)
    c=dict(a,energy=.15,texture=.099)
    candidates=[dict(fit=f,held=a) for f in (a,b,c)]
    assert f.propose(candidates)==2
