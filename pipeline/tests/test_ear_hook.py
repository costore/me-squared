import numpy as np
from scripts import ear_hook as hook
from scripts.saddle import volume,rings


class Side:
    def distance(self,p):
        n=np.zeros_like(p)
        n[...,0]=1.
        return p[...,0],n


def test_hook_follows_flesh_without_moving_joint():
    t=np.linspace(-1,1,62)
    center=np.c_[1.88-.61*np.exp(-t*t*6.),-6.*t*t,-29.*t]
    start,_=hook.clearance(Side(),hook.wrap(center,14))
    assert start.min()<-.16
    solved,info=hook.seat(Side(),center)
    assert np.array_equal(center[:4],solved[:4])
    assert info['after_mm']>.0 and info['after_mm']<.10
    assert info['before_mm']<-.16 and info['max_step_change_mm']<.10
    assert info['max_move_mm']<.4


def test_cap_is_round_and_correctly_oriented():
    z=np.arange(50,dtype=float)
    p=np.c_[z*0.,np.maximum(0.,z-21.)*.46,z]
    shape=hook.wrap(p,32,cap=True)
    assert len(shape)>len(z)+4
    assert 0.<np.ptp(shape[-1,:,0])<.23
    assert np.linalg.norm(shape[-1].mean(0)-p[-1])>1.
    assert volume(shape.reshape(-1,3),rings(len(shape),32))>190.


def test_clearance_includes_between_ring_samples():
    class Uneven(Side):
        def distance(self,p):
            d,n=super().distance(p)
            return d-.38*np.exp(-((p[...,2]-6.5)/.07)**2),n
    t=np.linspace(0,12,13)
    p=np.c_[1.6+t*0.,t*0.,t]
    pts=hook.wrap(p,24)
    assert Uneven().distance(pts)[0].min()>0.
    assert hook.clearance(Uneven(),pts)[0].min()<0.


def test_hook_and_pad_are_validated_before_publication():
    from scripts.pipeline import plan
    stages={s.label:s for s in plan()}
    keys=list(stages)
    assert keys.index('spectrum')<keys.index('saddle')<keys.index('ear_hook')<keys.index('studio')
    assert {'saddle.py','nose-rest.json','detailed.py'}<={p.name for p in stages['saddle'].files}
    assert {'ear_hook.py','ear-hook.json'}<={p.name for p in stages['ear_hook'].files}
