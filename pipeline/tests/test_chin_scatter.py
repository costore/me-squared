"""Interleaved Cycles probes of actual chin strands, with withheld columns excluded."""
import numpy as np
import pytest
from scripts import chin_scatter as c


def sample():
    xy=np.zeros((6,8,2),float)
    xy[:,:,0]=np.array([8.,8.33,11.,19.,30.,39.])[:,None]
    xy[:,:,1]=np.linspace(4.,18.,8)
    diam=np.full((6,8),.42)
    return xy,diam,(24,48)


def test_projection_mass_is_correct_and_offscreen_hair_is_excluded():
    xy,d,shape=sample()
    xy[1,:,1]=-20.
    A=c.basis(xy,d,shape)
    assert A.shape==(shape[0]*shape[1],len(xy))
    assert A[:,1].nnz==0
    assert np.isclose(A[:,0].sum(),.42*14.,rtol=.002)
    assert np.all(A.data>0.) and np.isfinite(A.data).all()
    with pytest.raises(ValueError):
        c.basis(xy,d*-1,shape)


def test_simultaneous_tags_never_cover_the_same_photo_sample():
    xy,d,shape=sample()
    A=c.basis(xy,d,shape)
    merit=np.array([.18,.11,.10,.19,.28,.15])
    groups=c.pack(A,merit,2,6)
    assert len(set(np.concatenate(groups)))==5
    assert any(0 in v for v in groups) and not any(2 in v for v in groups)
    for g in groups:
        assert np.max(A[:,g].getnnz(axis=1))==1
    assert all(len(v)<=2 for v in c.pack(A,merit,3,2))


def test_recovered_columns_do_not_borrow_the_intensity_of_other_fibres():
    xy,d,shape=sample()
    A=c.basis(xy,d,shape)
    groups=c.pack(A,np.ones(6),4,5)
    changes=[np.asarray(A[:,g].sum(1)).reshape(shape) for g in groups]
    response=c.isolate(A,groups,changes)
    assert np.allclose(response.toarray(),A.toarray())
    with pytest.raises(ValueError):
        c.isolate(A,[[0,1]],[changes[0]])
    with pytest.raises(ValueError):
        c.isolate(A,[[0],[0]],changes[:2])


def test_column_holdout_cannot_change_the_estimate_or_solution():
    xy,d,shape=sample()
    A=c.basis(xy,d,shape)
    mask=np.ones(shape)
    mask[:4]=0.
    mask[:,18:27]=0.
    ref=np.full(shape,.25)
    goal=ref+(A@np.array([.05,0.,.11,0.,0.,.09])).reshape(shape)
    t=c.residual(goal,ref,mask,1.)
    x,cost=c.solve(A,t,mask,.00001)
    goal[mask==0]=.998
    t2=c.residual(goal,ref,mask,1.)
    y,check=c.solve(A,t2,mask,.00001)
    assert np.array_equal(x,y) and cost==check
    assert x[3]==0. and x.max()>0 and x.max()<=1.
    assert cost['after']<cost['before']


def test_only_calibrated_chin_strands_gain_secondary_scattering():
    old=np.array([.64,0.,0.,.32,0.],dtype='f')
    ids=np.array([1,4],int)
    gains=np.array([.34,.93])
    assert np.array_equal(old,c.extend(old,ids,gains,0.))
    new=c.extend(old,ids,gains,1.48)
    assert new[4]==1 and new[1]==pytest.approx(.34*1.48)
    assert np.array_equal(new[[0,2,3]],old[[0,2,3]])
    for wrong in ([0,1],[4,4],[2,-1]):
        with pytest.raises(ValueError):
            c.extend(old,np.asarray(wrong),gains,1.)
    with pytest.raises(ValueError):
        c.extend(old,ids,np.array([2.,.34]),1.)


def test_existing_pigment_and_probe_integrity(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'CP',tmp_path)
    f=tmp_path/'wt.npy'
    val=np.array([0.,.93,.44],np.float32)
    with pytest.raises(ValueError):
        c.save_w(f,val,False)
    doc=c.save_w(f,val,True)
    assert c.save_w(f,val,False)==doc
    assert doc['file']=='wt.npy'
    np.save(f,val+.01)
    with pytest.raises(ValueError):
        c.save_w(f,val,True)
    assert np.allclose(np.load(f),val+.01)


def test_all_three_exposures_required_and_held_samples_cannot_select(monkeypatch):
    def pair(x,y):
        return dict(fit=dict(loss=x),held=dict(loss=y))
    ref=pair(1.,1.)
    good=pair(.8,.89)
    wrong=pair(.9,.54)
    regress=pair(.86,1.1)
    monkeypatch.setattr(c.sh,'better',lambda a,b:all(b[k]['loss']<a[k]['loss'] for k in a))
    trials=[ref,wrong,good]
    assert c.select(dict(screen=trials,verification=[ref,good],large=[ref,good]))==(2,True)
    assert c.select(dict(screen=trials,verification=[ref,good],large=[ref,regress]))==(2,False)
    with pytest.raises(ValueError):
        c.select(dict(screen=trials,verification=[ref,good]))
    assert c.select(dict(screen=[ref,ref]))==(0,False)
