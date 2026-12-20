"""A depth trial has to improve repeated measurements with the signed geometry kept."""
import pytest
import numpy as np
from scripts import chin_variant as c
from scripts.common import write,digest


def test_requires_an_independent_noise_seed_for_a_positive_decision(tmp_path):
    for name,data in [('chart',dict(seed=1)),('screen',dict(seed=2)),('verify',dict(seed=3))]:
        write(tmp_path/name/'plate.json',data)
    a=dict(fit=dict(score=2.,tone=1.,detail=1.,texture=1.,broad=1.),
           held=dict(score=2.,tone=1.,detail=1.,texture=1.,broad=1.))
    b={k:dict(v,score=1.7) for k,v in a.items()}
    p=[[0]*8,[.1]*8]
    def pair(name,rows):
        write(tmp_path/(name+'.json'),dict(trials=p,index=1,accepted=True,scores=rows,
              plate=name,sha=digest(tmp_path/name/'plate.json')))
    pair('screen',[a,b])
    pair('verify',[a,b])
    assert c.confirm(tmp_path,p[1])
    pair('verify',[b,a])
    assert not c.confirm(tmp_path,p[1])
    pair('verify',[a,b])
    write(tmp_path/'verify/plate.json',dict(seed=2))
    with pytest.raises(ValueError):c.confirm(tmp_path,p[1])
    pair('verify',[a,b])
    with pytest.raises(ValueError,match='independent'):c.confirm(tmp_path,p[1])


def test_transport_does_not_reseat_hair_outside_the_changed_region():
    from scripts.camera import Camera
    class Plane:
        def distance(self,x):
            return x[...,2]-108.,np.broadcast_to([0.,0.,1.],x.shape).copy()
    cam=Camera(1280,1707,[0.,0.,0.,0.,0.,430.,1850.])
    p=np.zeros((5,11,3),'f')
    p[:,:,1]=np.array([-44.,-48.,54.,-77.,-35.])[:,None]
    p[:,:,2]=np.linspace(107.941,108.5,11)
    before=p.copy()
    adjusted,proof=c.attach('beard',p,Plane(),cam,np.array([.065]*8))
    np.testing.assert_array_equal(before,p)
    np.testing.assert_array_equal(adjusted[2:],p[2:])
    assert not np.array_equal(adjusted[:2],before[:2])
    assert proof['count']==2
    assert proof['after']['unattached']==proof['after']['submerged_tips']==0
    with pytest.raises(ValueError):
        c.attach('brows',p,Plane(),cam,np.ones(8)*.065)


def test_new_cage_must_improve_the_actual_reopened_render_without_identity_drift():
    base=dict(score=.11,detail=.05,texture=.04,tone=.08,broad=.06)
    before=dict(fit=base,held=base)
    after={k:dict(v,score=.10) for k,v in before.items()}
    metrics=dict(identity_cosine=.88,render_landmarks=dict(mean_px=2.3),
                 regions=dict(beard=dict(delta_e76=3.8),skin=dict(delta_e76=3.)))
    assert c.promote(before,after,metrics,metrics)
    assert not c.promote(before,before,metrics,metrics)
    assert not c.promote(before,after,metrics,dict(metrics,identity_cosine=.83))
    assert not c.promote(before,after,metrics,dict(metrics,render_landmarks=dict(mean_px=3.8)))
    assert not c.promote(before,after,metrics,dict(metrics,regions=dict(
              beard=dict(delta_e76=4.2),skin=dict(delta_e76=2.97))))
