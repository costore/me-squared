import numpy as np
import pytest
from scripts import arm_profile as ap


def stock():
    a=np.arange(14)*np.pi/7.
    p=np.zeros((90,14,3))
    p[:,:,0]=.79*np.cos(a)
    p[:,:,1]=-1.06*np.sin(a)
    p[:,:,2]=-np.arange(90)[:,None]
    return p


def test_move_stays_between_two_unchanged_stops():
    a=stock()
    params=[.95,.45,.27,2.15,.35,.70]
    for side in 'RL':
        b=ap.shape(a,side,params)
        assert np.array_equal(b[np.r_[:4,84:90]],a[np.r_[:4,84:90]])
        assert np.max(abs(np.diff(b.mean(1),n=2,axis=0)))<.085
        z=b.mean(1)[:,2]
        assert np.all(np.diff(z)<-.96)
        assert np.min(np.linalg.norm(b-b.mean(1)[:,None],axis=2))>.415
        assert (b[38,:,1].mean()<0)==(side=='R')
        assert b[23,:,0].mean()<0
    assert np.array_equal(a,stock())


def test_overshoot_rejected():
    for v in [[0.]*3,[0.,1.,1.,800.,1.,0.],[0.,0.,.22,1.,.34,np.nan]]:
        with pytest.raises(ValueError):
            ap.shape(stock(),'L',v)


def test_local_fit_cannot_see_holdout_or_change_inner_rim():
    src=np.ones((60,64,3),'f')*.5
    masks=ap.masks(60,64)
    assert not (masks[0]&masks[1]).any()
    assert (masks[0]|masks[1]).all()
    variant=src.copy()
    variant[masks[1]]=.1
    values=ap.errors(src,variant)
    assert values['fit']==0.
    assert values['held']>.2
    def item(f,h):
        return dict(arm=[dict(fit=f,held=h,all=(f+h)/2)]*2)
    rows=[item(.3,.3),item(.23,.19),item(.15,.25),item(.17,.11)]
    assert ap.winner(rows)==2
    assert not ap.improved(rows[1],rows[2])
    assert ap.improved(rows[1],rows[3])
    assert ap.winner(rows[:2])==1


def test_fit_uses_a_finite_repeatable_design():
    params=ap.candidates()
    assert params==ap.candidates()
    assert len(params)>=20
    assert len({tuple(x) for x in params})==len(params)
    for p in params:
        ap.shape(stock(),'L',p)

def test_unpaired_or_worse_sweeps_cannot_qualify():
    def row(c):
        return dict(arm=[dict(fit=c,held=c,all=c)]*2,
                    profiles=[{k:{'cost':c} for k in ('fit','held','all')}]*2,bridge=.02)
    controls=[row(.4),row(.31),row(.21)]
    exposure={k:controls for k in ('screen','repeat','print')}
    assert ap.paired(exposure)
    assert not ap.paired({'screen':controls,'repeat':controls})
    assert not ap.paired(dict(exposure,repeat=controls[:2]))
    assert not ap.paired(dict(exposure,print=controls[:2]+[row(.31)]))
    assert not ap.paired(dict(exposure,print=controls[:2]+[dict(row(.25),bridge=.18)]))
    assert not ap.paired(dict(exposure,repeat=controls[:2]+[dict(row(.25),profiles=row(.38)['profiles'])]))

def test_refine_only_uses_measured_fit_columns_and_respects_shape_bounds():
    def row(v):
        return dict(arm=[dict(fit=v,held=2.-v,all=1.)]*2)
    controls=[dict(params=[]),dict(params=['stock'])]+[dict(params=p) for p in ap.candidates()]
    values=[row(float(i)) for i in np.arange(len(controls))[::-1]]
    trials=ap.refine(controls,values)
    assert trials[:2]==controls[:2]
    for v in values:
        v['arm'][0]['held']=-100.
    assert trials==ap.refine(controls,values)
    assert len(trials)>15
    for q in trials[2:]:
        ap.shape(stock(),'R',q['params'])
        data=ap.finish(q['params'][-1])
        assert .03<data['Roughness']<.6 and 0.<data['Metallic']<1.
        assert min(data['Base Color'])>0.
