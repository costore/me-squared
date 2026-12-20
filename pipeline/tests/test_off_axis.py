import pytest
import numpy as np
from scripts import off_axis as oa


def test_projected_lenses_include_off_axis_views_and_exclude_wire():
    scene=dict(eye='Portrait • right45',position_m=[0.,0.,0.],lens_mm=100.,
               camera_matrix=np.eye(4),resolution=[720,900])
    square=np.array([[-10.,-10.,-500.],[10.,-10.,-500.],[10.,10.,-500.],[-10.,10.,-500.]])
    masks=oa.project(scene,np.stack([square-[-30,0,0],square+[-30,0,0]]))
    assert masks.shape==(2,900,720)
    assert masks[0,450,510] and not masks[0,450,560] and masks[1,450,210]
    assert not oa.project(scene,np.stack([square,square]))[:,3,4].any()
    with pytest.raises(ValueError):
        oa.project(scene,np.stack([square,square+np.array([0.,0.,750.])]))


def test_only_the_luminous_stripe_is_attributed_to_the_panel():
    y,x=np.mgrid[:130,:180]
    dark=np.float32(.05+.01*y/130)
    hub=(x>61)&(x<75)&(y>21)&(y<112)
    mask=(x>28)&(x<153)&(y>13)&(y<120)
    m={'Fill':dark*.8,'Edge':np.float32(hub)*.081,'Ambient':dark*.2}
    m['Combined']=sum(m.values())
    test=oa.glare(m,mask)
    assert test['dominant']=='Edge' and test['contrast']>.024
    assert test['attribution']['Edge']>.87
    m['Combined']=m['Combined']*1.7
    with pytest.raises(ValueError):
        oa.glare(m,mask)
