import numpy as np
import pytest
from scripts import pupil_registration as pr


def test_backprojection_uses_full_sensor_and_pixel_centres():
    y,x=np.mgrid[:320,:500]
    labels=np.zeros((320,500),'u1')
    labels[(x-232)**2+(y-169)**2<124**2]=1
    labels[(x-232)**2+(y-169)**2<53**2]=2
    a=pr.project(labels,[1700,1120,2200,1440],[4096,2662],[1720,1160,2180,1420],0)
    assert a[129,212]==2 and a[100,120]==1 and a[0,0]==0
    b=pr.project(labels,[1700,1120,2200,1440],[2048,1331],[860,580,1090,710],1)
    assert b[64,106]==2 and b[50,60]==1 and b[0,0]==0
    assert abs((b==2).sum()*4/(a==2).sum()-1.)<.12
    with pytest.raises(ValueError):
        pr.project(labels,[1700,1120,2199,1440],[2048,1331],[860,580,1090,710],1)


def test_mist_below_ordinary_highlight_threshold_is_charged():
    board=np.ones((200,200),'u1')
    board[:,80:120]=2
    y=np.where(board==1,.064,.018)
    y[10:22,92:104]=.53
    first=pr.measure(y,board)
    second=pr.measure(y+.062*(board==2),board)
    assert first['contrast']>0 and second['contrast']<0
    assert second['mist']>first['mist']+.6
    with pytest.raises(ValueError):
        pr.measure(y,np.zeros_like(board))


def test_pupil_safety_never_rewards_pigment_loss_or_veiling_glare():
    base=dict(pupil=.014,annulus=.022,contrast=.008,dark=.125,glint=.05,mist=.16,bright=.045)
    visible=dict(base,contrast=.022,annulus=.036,dark=.067)
    assert pr.clear(base,visible)
    assert not pr.clear(base,dict(visible,glint=.19))
    assert not pr.clear(base,dict(visible,contrast=.006))
    assert not pr.clear(base,dict(visible,mist=.28))
    assert not pr.clear(base,dict(visible,bright=.082))


def test_additional_light_designs_are_physical_and_avoid_duplicate_directions():
    table=pr.sweep(6)
    assert len(table)==64
    from scripts.iris_flash import OPT
    for trial in table:
        assert len(set(trial)&set(OPT['anchors']))==1
        assert not set(trial)&{'North','Beauty'}
        assert all(0<=v<=2 for v in trial.values())
    assert len(set(tuple(sorted(x.items())) for x in table))==len(table)
