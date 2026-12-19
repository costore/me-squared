import numpy as np
import pytest
from scripts.rim_section import rolling, profile_cost, match


def project(v, origin):
    return (v-origin)[...,:2]/(origin[2]-v[...,2:])*1900.


def test_stock_roll_has_closed_rounded_section_and_preserves_each_edge_in_projection():
    t=np.arange(32)*np.pi/16
    v=np.array([[29.,23.,99.],[52.,28.,103.]])
    origin=np.array([-3.,-.8,459.])
    band=v[:,None]+np.stack([np.cos(t)*.38,np.zeros_like(t),-np.sin(t)*.69],1)
    pos=rolling(band,origin,.704,1.68,3.25,.98)
    assert np.allclose(pos[:,:,2].min(1),v[:,2]-1.68,atol=.005)
    assert np.allclose(pos[:,:,2].max(1),v[:,2]+.704,atol=.005)
    for fn in (np.min,np.max):
        prev=fn(project(band,origin)[:,:,0],axis=1)
        new=fn(project(pos,origin)[:,:,0],axis=1)
        assert np.allclose(prev,new,atol=.065)
    step=np.roll(pos,-1,axis=1)-pos
    assert (np.linalg.norm(step,axis=-1)>.01).all()
    assert (np.cross(step,np.roll(step,-1,axis=1))[:,:,1]>0.).all()


def test_elastic_gauge_disallows_negative_and_zero_radii():
    with pytest.raises(ValueError):
        rolling(np.zeros((20,20,3)),np.array([0.,0.,340.]),.65,.98,2.3,1.)


def test_match_emphasizes_shadow_gradient_and_screens_excessive_or_off_center_wires():
    base=profile_cost(.0833,.103,.95,.76,29.16)
    assert match(base,profile_cost(.082,.10,.91,.76,25.19))
    assert not match(base,profile_cost(.082,.10,.91,1.63,13.12))
    assert not match(base,profile_cost(.087,.111,1.4,.74,28.81))
