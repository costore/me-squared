"""Geometry and holdout invariants for the spectacle endpiece fit."""
import numpy as np
import pytest
from scripts import endpiece as ep


def cylinder(n,m,radius,depth):
    t=np.arange(m)*2*np.pi/m
    p=np.zeros((n,m,3))
    p[:,:,0]=np.linspace(0,8,n)[:,None]
    p[:,:,1]=radius*np.cos(t)
    p[:,:,2]=-depth*np.sin(t)
    return p


def parts():
    body=cylinder(20,18,1.34,1.45)
    stem=cylinder(90,14,.79,1.06)
    stem[:,:,0]=8+np.sin(np.arange(14)*np.pi/7.)
    stem[:,:,2]=-np.arange(90)[:,None]
    pin=cylinder(2,14,.72,.72)[:,:,[1,0,2]]
    pin[:,:,0]+=7.18
    pin[:,:,1]=np.array([-1.43,1.43])[:,None]
    return dict(Hinge=body,Temple=stem,Pin=pin)


def setting():
    return [4.6,.07,.24,.06,.8,.6,.65,.5]


@pytest.mark.parametrize('side',['L','R'])
def test_fitted_geometry_is_local_and_smooth(side):
    a=parts()
    if side=='R':
        for v in a.values():
            v[:,:,0]*=-1.
    initial={k:v.copy() for k,v in a.items()}
    b=ep.transform(a,side,setting())
    assert all(np.array_equal(a[k],initial[k]) for k in a)
    assert all(np.isfinite(v).all() for v in b.values())
    assert np.array_equal(a['Temple'][72:],b['Temple'][72:])
    assert b['Hinge'].shape[1]>=48
    assert b['Hinge'].shape[0]>20
    # The first and last profile no longer occupy the same plane.
    center=b['Hinge'].mean(1)
    assert np.all(np.diff(abs(center[:,0]))>0.)
    assert .2<8-abs(center[-1,0])<.85
    assert np.linalg.norm(b['Temple'][0].mean(0)-center[-1])<.03
    assert np.linalg.norm(center[-7]-b['Pin'].mean((0,1)))<.45
    assert np.max(np.linalg.norm(np.diff(b['Temple'].mean(1),n=2,axis=0),axis=1))<.13
    assert np.min(np.linalg.norm(np.roll(b['Hinge'],-1,1)-b['Hinge'],axis=2))>1.e-4


def test_only_safe_controls():
    for bad in ([2,0],setting()[:-1]+[np.nan],[14]+setting()[1:],setting()[:4]+[3]+setting()[5:]):
        with pytest.raises(ValueError):
            ep.transform(parts(),'R',bad)


def test_reserve_pixels_are_excluded_and_holdout_can_veto():
    u,v=np.mgrid[:48,:76]
    a=np.zeros((48,76,3),'f')+.46
    a[(u>=15)&(u<30)]=.12
    train,held=ep.partition(76)
    assert np.all(train!=held) and held.mean()>.19
    different=a.copy()
    different[:,held]=.7
    report=ep.profile(a,different,25,15,1)
    assert report['fit']['cost']==0.
    assert report['held']['cost']>.02
    old=ep.profile(a,a+.09,25,15,1)
    assert not ep.pass_pair([old,old],[report,report])
    best=ep.profile(a,a,25,15,1)
    assert ep.pass_pair([old,old],[best,best])
    assert not ep.pass_pair([old,old],[best,old])


def test_winner_does_not_depend_on_unseen_sections():
    def item(cost,r):
        return {'fit':{'cost':cost},'held':{'cost':r}}
    rows=[[item(1,1)]*2,[item(.38,2)]*2,[item(.41,.2)]*2]
    assert ep.choose(rows)==1
    rows[2][0]['held']['cost']=0.
    assert ep.choose(rows)==1
    assert ep.choose([rows[0],rows[0]])==0

def test_root_recession_does_not_move_the_other_rim_or_reduce_gauge():
    a=parts()['Hinge']
    b=ep.transform(parts(),'L',setting())['Hinge']
    x=b[0].mean(0)
    assert .45<x[0]<.6
    hoop=cylinder(40,18,.69,.86)
    hoop[:,:,0]*=2.48
    fixed=ep.bridge(hoop)
    assert np.array_equal(fixed[4:],hoop[4:])
    assert np.allclose(fixed[0]-fixed[0].mean(0),hoop[0]-hoop[0].mean(0))
    assert .36<(fixed-hoop)[0,:,0].mean()<.44
    assert (np.diff(fixed.mean(1)[:,0])>0).all()


def test_exact_mechanical_edges():
    expected={'Temple':48,'Eyewire':22,'Lens':0,'Inner bevel':0,'Pin':11,'Pivot sleeve':9}
    assert ep.connected(expected)
    for name in expected:
        bad=dict(expected)
        bad[name]=1 if bad[name]==0 else 0
        assert not ep.connected(bad)
        assert not ep.connected({k:v for k,v in expected.items() if k!=name})

def test_repeatable_initial_design_and_interior_refit():
    x=ep.design()
    assert x==ep.design() and x[0]=={'params':[]}
    assert len(x)>15 and len({str(s) for s in x})==len(x)
    for control in x[1:]:
        ep.transform(parts(),'L',control['params'])
    def fake(row):
        v=np.asarray(row['params'])
        cost=np.sum((v-np.array(setting()))**2) if v.size else 18.
        return [{'fit':{'cost':float(cost)},'held':{'cost':2.}}]*2
    y=[fake(s) for s in x]
    refine=ep.refine(x,y)
    y[3][0]['held']['cost']=-125.
    assert refine==ep.refine(x,y)
    assert refine[0]==x[0] and all(not s in x for s in refine[1:])
    for c in refine[1:]:
        ep.transform(parts(),'L',c['params'])
    assert len(refine)>=4

def test_bridge_and_joints_are_mandatory():
    def row(mult,bridge):
        return dict(profiles=[{k:{'cost':mult} for k in ('fit','held','all')}]*2,bridge=bridge)
    assert ep.test_frames([row(.5,.12),row(.2,.12)])
    assert not ep.test_frames([row(.5,.12),row(.2,.275)])
    assert not ep.test_frames([row(.5,.12),row(.51,.07)])
    assert not ep.test_frames([row(.5,.12)])
    assert ep.mount_valid({'surfaces':{str(i):dict(crossings=0,negative_samples=0,min_gap_mm=.18) for i in range(23)}})
    assert not ep.mount_valid({'surfaces':{}})
    assert not ep.mount_valid({'surfaces':{str(i):dict(crossings=i==19,negative_samples=0,min_gap_mm=.18) for i in range(23)}})

def test_a_better_frame_cannot_cover_a_deteriorating_face():
    def row(mult):
        return dict(profiles=[{k:{'cost':mult} for k in ('fit','held','all')}]*2,bridge=.053)
    base={'dino':[.045,.045],'aligned':[.91,.911],'delta_e':[[14.,6.,4.],[13.,6.,4.]]}
    args=([row(.5),row(.36)],True,True)
    assert ep.accepted(*args,base,[[26.,20.,6.],[24.,20.,6.]],.1,.10005)
    for k,bad in [('aligned',[.91,.905]),('dino',[.045,.046]),('delta_e',[[14.,6.,4.],[13.,6.2,4.]])]:
        assert not ep.accepted(*args,{**base,k:bad},[[26.,20.,6.],[24.,20.,6.]],.1,.10005)
    assert not ep.accepted(args[0],False,True,base,[[26.,20.,6.],[24.,20.,6.]],.1,.1)
    assert not ep.accepted(args[0],True,False,base,[[26.,20.,6.],[24.,20.,6.]],.1,.1)
